#!/usr/bin/env python3
"""
DVR Magic — restorasi rekaman DVR FPV analog (CVBS / 5.8 GHz receiver).

Tahapan:
  1. analyze   : ukur noise, deteksi dropout (salju/static), deteksi band head-switching
  2. repair    : isi ulang frame/baris rusak dari tetangga (motion-compensated + temporal median)
  3. restore   : deinterlace, perbaiki chroma bleed, denoise, kontras, sharpen, upscale
  4. frames    : frame generation (minterpolate) untuk 30 -> 60 fps

Semua keputusan filter diturunkan dari hasil analyze, bukan preset buta.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque

import numpy as np

try:                       # sembunyikan jendela console proses anak (Windows)
    import nowin           # noqa: F401
except Exception:          # noqa: BLE001
    pass

def _find_tool(name):
    """Cari ffmpeg/ffprobe: PATH, lalu folder bundel di sebelah skrip atau di atasnya."""
    exe = name + (".exe" if os.name == "nt" else "")
    found = shutil.which(name)
    if found:
        return found
    here = os.path.dirname(os.path.abspath(__file__))
    for rel in (".", "..", os.path.join("..", ".."), "bin", os.path.join("..", "bin")):
        cand = os.path.abspath(os.path.join(here, rel, exe))
        if os.path.exists(cand):
            return cand
        cand = os.path.abspath(os.path.join(here, rel, "ffmpeg", "bin", exe))
        if os.path.exists(cand):
            return cand
    return name


FFMPEG = _find_tool("ffmpeg")
FFPROBE = _find_tool("ffprobe")


class Dibatalkan(Exception):
    """Proses dihentikan dari tombol Stop."""


# Diisi GUI dengan threading.Event. Dicek di titik-titik berat supaya Stop
# langsung berpengaruh tanpa menunggu satu tahap selesai.
CANCEL = None


def _cek_cancel():
    if CANCEL is not None and CANCEL.is_set():
        raise Dibatalkan("dihentikan")


class _Hasil:
    """Wadah sederhana pengganti subprocess.CompletedProcess."""

    def __init__(self, stdout, returncode):
        self.stdout = stdout
        self.returncode = returncode


def _capture(cmd, timeout=1800):
    """Jalankan perintah sampai selesai, tapi bisa dimatikan lewat CANCEL."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    potong = []
    t0 = time.time()
    try:
        while True:
            blok = p.stdout.read(1 << 20)
            if not blok:
                break
            potong.append(blok)
            if CANCEL is not None and CANCEL.is_set():
                raise Dibatalkan("dihentikan")
            if time.time() - t0 > timeout:
                raise RuntimeError("perintah terlalu lama")
    finally:
        if p.poll() is None:
            p.kill()
        p.stdout.close()
        p.wait()
    return _Hasil(b"".join(potong), p.returncode)




# ---------------------------------------------------------------- probing
def probe(path):
    cmd = [FFPROBE, "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", path]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"ffprobe gagal: {out.stderr.strip()[:300]}")
    data = json.loads(out.stdout)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    if v is None:
        raise SystemExit("tidak ada stream video di file ini")
    num, den = (v.get("avg_frame_rate") or "30/1").split("/")
    fps = float(num) / float(den) if float(den) else 30.0
    if fps <= 0 or fps > 240:
        fps = 30.0
    sar = 1.0
    sar_raw = (v.get("sample_aspect_ratio") or "").replace(":", "/")
    try:
        if sar_raw:
            a, b = sar_raw.split("/")
            if float(a) > 0 and float(b) > 0:
                sar = float(a) / float(b)
    except (ValueError, ZeroDivisionError):
        sar = 1.0
    return {
        "path": path,
        "width": int(v["width"]),
        "height": int(v["height"]),
        "fps": round(fps, 3),
        "sar": round(sar, 4),
        "codec": v.get("codec_name"),
        "pix_fmt": v.get("pix_fmt"),
        "field_order": v.get("field_order", "progressive"),
        "duration": float(data["format"].get("duration") or 0),
        "nb_frames": int(v.get("nb_frames") or 0),
        "has_audio": any(s["codec_type"] == "audio" for s in data["streams"]),
    }


def frame_count(info):
    if info["nb_frames"]:
        return info["nb_frames"]
    if info["duration"]:
        return int(round(info["duration"] * info["fps"]))
    return 0


# ---------------------------------------------------------------- reading
class Reader:
    """Baca frame mentah dari ffmpeg, satu per satu, dengan lookahead."""

    def __init__(self, path, w, h, pix_fmt="rgb24", vf=None):
        self.w, self.h, self.ch = w, h, (3 if pix_fmt == "rgb24" else 1)
        cmd = [FFMPEG, "-v", "error", "-i", path]
        if vf:
            cmd += ["-vf", vf]
        cmd += ["-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, bufsize=10 ** 8)
        self.size = w * h * self.ch

    def __iter__(self):
        while True:
            buf = self.p.stdout.read(self.size)
            if len(buf) < self.size:
                break
            if CANCEL is not None and CANCEL.is_set():
                self.close()
                raise Dibatalkan("dihentikan")
            a = np.frombuffer(buf, np.uint8)
            yield a.reshape(self.h, self.w, self.ch) if self.ch == 3 else a.reshape(self.h, self.w)

    def close(self):
        try:
            self.p.stdout.close()
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


class Writer:
    """Tulis frame mentah ke ffmpeg untuk di-encode."""

    def __init__(self, path, w, h, fps, crf=16, preset="medium", extra_vf=None):
        cmd = [FFMPEG, "-y", "-v", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
        if extra_vf:
            cmd += ["-vf", extra_vf]
        cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.path = path

    def write(self, arr):
        self.p.stdin.write(np.ascontiguousarray(arr).tobytes())

    def close(self):
        self.p.stdin.close()
        err = self.p.stderr.read().decode()[:400]
        if self.p.wait() != 0:
            raise SystemExit(f"encode gagal: {err}")


# ---------------------------------------------------------------- analysis
def detect_pillarbox(path, samples=24, thresh=6):
    """Cari bingkai hitam kiri/kanan (pillarbox) pada rekaman DVR panel goggles.

    Rekaman DVR Goggles 3 bukan sinyal analog: itu write-back panel 1920x1080
    16:9 yang memuat gambar 4:3 di tengah, jadi 240 px kiri dan 240 px kanan
    selalu hitam murni. Percuma ikut di-denoise, di-encode, dan dihitung PSNR.

    Kembalikan (kiri, kanan, atas, bawah) dalam piksel, 0 kalau tidak terdeteksi.
    Ambang thresh=6 (dari 255) menjaga supaya gradasi gelap asli tidak ikut
    terpotong.
    """
    info = probe(path)
    w, h = info["width"], info["height"]
    if w < 32 or h < 32:
        return 0, 0, 0, 0
    cmd = [FFMPEG, "-v", "error", "-i", path]
    if info.get("duration"):
        # sebar sampel sepanjang klip, jangan cuma awal (bisa masih fade-in hitam)
        pts = " + ".join(f"between(t,{info['duration'] * (i + 0.5) / samples:.3f},"
                         f"{info['duration'] * (i + 0.5) / samples + 0.05:.3f})"
                         for i in range(samples))
        cmd += ["-vf", f"select='{pts}',format=gray,scale={min(w, 480)}:-2:flags=neighbor"]
    else:
        cmd += ["-vf", f"format=gray,scale={min(w, 480)}:-2:flags=neighbor",
                "-frames:v", str(samples)]
    cmd += ["-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    aw = min(w, 480)
    ah = h if w <= 480 else int(round(h * aw / w))
    ah -= ah % 2
    n = len(raw) // max(aw * ah, 1)
    if n < 1:
        return 0, 0, 0, 0
    a = np.frombuffer(raw[: n * aw * ah], np.uint8).reshape(n, ah, aw).astype(np.float32)
    # Pakai persentil 99.5%, bukan maksimum: dering kompresi H.264 di tepi bar
    # bisa menyisipkan beberapa piksel terang di dalam bingkai hitam.
    peak = np.percentile(a, 99.5, axis=(0, 1))
    rows = np.percentile(a, 99.5, axis=(0, 2))

    # Ambang HARUS relatif. Rekaman H.264 nyata menyimpan "hitam" di sekitar
    # 16-20 (limited range), bukan 0. Ambang absolut 6/255 terbukti gagal pada
    # klip berbar bernilai 14. Acuan = median puncak kolom di 50% tengah gambar;
    # bar dianggap mati kalau puncaknya di bawah 22% acuan itu, tapi tidak
    # pernah di bawah `thresh` (supaya adegan malam gelap tidak ikut terpotong).
    mid = peak[len(peak) // 4: len(peak) * 3 // 4]
    ref = float(np.median(mid)) if len(mid) else 255.0
    thr_x = max(thresh, ref * 0.22)
    midr = rows[len(rows) // 4: len(rows) * 3 // 4]
    refr = float(np.median(midr)) if len(midr) else 255.0
    thr_y = max(thresh, refr * 0.22)

    def edge_span(v, t):
        on = v > t
        if not on.any():
            # Tidak ada satu pun kolom/baris yang lebih terang dari ambang:
            # ini bingkai gelap merata, bukan pillarbox. Kembalikan rentang
            # penuh supaya dianggap "tidak ada bar".
            return 0, len(v) - 1
        return int(np.argmax(on)), int(len(v) - 1 - np.argmax(on[::-1]))

    x0, x1 = edge_span(peak, thr_x)
    y0, y1 = edge_span(rows, thr_y)
    if x0 == 0 and x1 == len(peak) - 1:
        return 0, 0, 0, 0             # tidak ada bar sama sekali
    # buang bar yang terlalu tipis (<1%) supaya tepi blur tidak ikut terpotong
    lbar = x0 if x0 > max(4, aw // 100) else 0
    rbar = (len(peak) - 1 - x1) if (len(peak) - 1 - x1) > max(4, aw // 100) else 0
    tbar = y0 if y0 > max(4, ah // 100) else 0
    bbar = (len(rows) - 1 - y1) if (len(rows) - 1 - y1) > max(4, ah // 100) else 0
    sx, sy = w / aw, h / ah
    return (int(round(lbar * sx)), int(round(rbar * sx)),
            int(round(tbar * sy)), int(round(bbar * sy)))


def _lag1_corr(g):
    """Korelasi piksel bertetangga. Salju/static mendekati 0, gambar nyata jauh lebih tinggi."""
    a = g[:, :-1].ravel().astype(np.float32)
    b = g[:, 1:].ravel().astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum())) + 1e-9
    return float((a * b).sum() / den)


def _field_blur(a):
    """Blur vertikal di dalam satu field. Noise turun, selisih antar-field (combing) tetap."""
    if a.shape[0] < 3:
        return a
    return (a[:-2] + 2 * a[1:-1] + a[2:]) / 4.0


def _combing(g, skip_bottom=0.15):
    """
    Skor combing: persentil 99 selisih baris ganjil terhadap interpolasi baris genap,
    diukur setelah blur di dalam field supaya noise tidak dihitung sebagai combing.
    Baris bawah dibuang karena di sana ada band head-switching yang selalu "bercombing".
    Progressive bersih < 6. Noise analog bisa menaikkannya, jadi angka ini dipakai
    sebagai bukti tambahan, bukan satu-satunya penentu.
    """
    if g.shape[0] < 7:
        return 0.0
    h = int(g.shape[0] * (1.0 - skip_bottom))
    g = g[:max(8, h)]
    odd = _field_blur(g[1::2].astype(np.float32))
    even = _field_blur(g[0::2].astype(np.float32))
    if odd.shape[0] < 3 or even.shape[0] < 3:
        return 0.0
    interp = (even[:-1] + even[1:]) / 2.0
    n = min(odd.shape[0], interp.shape[0])
    return float(np.percentile(np.abs(odd[:n] - interp[:n]), 99))


def analyze(path, sample_max=1200):
    """Statistik per frame + deteksi dropout. Dibaca dari crop resolusi asli."""
    info = probe(path)
    # Penting: crop, jangan scale. Downscale menghapus bukti interlacing
    # sebelum sempat diukur, dan deteksi 60i jadi selalu meleset.
    aw = min(320, info["width"])
    ah = min(240, info["height"])
    ax = (info["width"] - aw) // 2
    # crop menempel ke bawah: band head-switching ada di baris terbawah,
    # kalau crop di tengah band itu tidak pernah ikut terukur.
    ay = max(0, info["height"] - ah)
    vf = f"crop={aw}:{ah}:{ax}:{ay}"

    stats = {"motion": [], "sharp": [], "noise": [], "dropout": [], "comb": []}
    prev = None
    prev2 = None

    r = Reader(path, aw, ah, "gray", vf=vf)
    for f in r:
        _cek_cancel()
        g = f.astype(np.int16)
        std = float(g.std())
        corr = _lag1_corr(g)
        stats["comb"].append(_combing(g))

        # dropout total: salju penuh. Isinya acak -> korelasi tetangga runtuh,
        # kontras tetap tinggi. Diukur dari frame itu sendiri, bukan dari selisih.
        snow = corr < 0.20 and std > 20.0

        band = False
        if prev is not None:
            d = np.abs(g - prev)
            motion = float(d.mean())
            stats["motion"].append(motion)
            # dropout parsial: deretan baris yang mayoritas berubah, di luar 3% bawah
            # (band head-switching selalu rusak, itu bukan dropout).
            # Batas atas penting: kalau hampir semua baris berubah, itu pergantian
            # frame total (mis. keluar dari salju), bukan band rusak.
            if not snow:
                # 10% bawah dibuang: band head-switching selalu berubah di situ
                usable = int(ah * 0.90)
                rows = (d[:usable] > 34).mean(axis=1)
                frac = float((rows > 0.75).mean())
                band = 0.15 < frac < 0.60
        else:
            stats["motion"].append(0.0)

        stats["dropout"].append(bool(snow or band))

        gy = np.abs(np.diff(g, axis=0)).mean()
        gx = np.abs(np.diff(g, axis=1)).mean()
        stats["sharp"].append(float(gx + gy))

        if prev2 is not None:
            med = (prev.astype(np.float32) + g + prev2.astype(np.float32)) / 3.0
            stats["noise"].append(float(np.abs(g - med).mean()))
        else:
            stats["noise"].append(0.0)

        # profil beda antar baris, untuk menemukan band head-switching di bawah
        if len(stats.setdefault("rowdiff", [])) < 60:
            stats["rowdiff"].append(np.abs(np.diff(g.astype(np.float32), axis=0)).mean(axis=1))

        prev2, prev = prev, g
    r.close()

    n = len(stats["motion"])
    if n == 0:
        raise SystemExit("tidak ada frame yang terbaca")

    drop_idx = [i for i, v in enumerate(stats["dropout"]) if v]
    motion = np.array(stats["motion"][1:]) if n > 1 else np.array([0.0])
    noise = np.array(stats["noise"][2:]) if n > 2 else np.array([0.0])
    sharp = np.array(stats["sharp"])

    # Buang bingkai hitam panel (pillarbox) sebelum apa pun dihitung. Rekaman DVR
    # Goggles 3 = write-back panel 16:9 berisi gambar 4:3; 240 px kiri/kanan mati.
    l, r, t, b = detect_pillarbox(path)
    pillarbox = {"left": l, "right": r, "top": t, "bottom": b}
    crop = ""
    if l or r or t or b:
        cw = info["width"] - l - r
        ch = info["height"] - t - b
        if cw >= 64 and ch >= 64:
            crop = f"crop={cw - cw % 2}:{ch - ch % 2}:{l}:{t}"
        else:
            pillarbox = {"left": 0, "right": 0, "top": 0, "bottom": 0}

    interlaced = info["field_order"] in ("tt", "bb", "tb", "bt")
    comb = np.array(stats["comb"][1:]) if len(stats["comb"]) > 1 else np.array([0.0])
    comb_score = round(float(np.median(comb)), 2)
    # Metadata DVR sering bohong. Kalau ditandai progressive tapi combing tinggi,
    # laporkan sebagai kecurigaan dan biarkan Owner yang memutuskan.
    interlace_suspect = (not interlaced) and comb_score > 20.0

    # band head-switching: cari baris terbawah yang bedanya jauh di atas normal
    head_switch_lines = 0
    if stats.get("rowdiff"):
        prof = np.median(np.stack(stats["rowdiff"]), axis=0)
        med = float(np.median(prof)) + 1e-6
        ref = float(np.percentile(prof, 50)) + 1e-6
        n_hs = 0
        for i in range(len(prof) - 1, -1, -1):
            if prof[i] > 3.0 * ref:
                n_hs += 1
            else:
                break
        head_switch_lines = min(n_hs, int(ah * 0.12))

    return {
        "info": info,
        "frames": n,
        "pillarbox": pillarbox,
        "crop": crop,
        "interlaced": interlaced,
        "comb_score": comb_score,
        "interlace_suspect": interlace_suspect,
        "head_switch_lines": head_switch_lines,
        "dropout_frames": drop_idx,
        "dropout_ratio": round(len(drop_idx) / n, 4),
        "motion_mean": round(float(motion.mean()), 2),
        "motion_p95": round(float(np.percentile(motion, 95)), 2),
        "noise_mean": round(float(noise.mean()), 3),
        "sharp_mean": round(float(sharp.mean()), 3),
        # ambang pemilihan preset
        "grade": {
            "noise": "heavy" if noise.mean() > 3.2 else ("medium" if noise.mean() > 1.6 else "light"),
            "motion": "high" if np.percentile(motion, 95) > 12 else "normal",
        },
    }


# ---------------------------------------------------------------- repair
def phase_shift(a, b):
    """Translasi global a->b lewat phase correlation (numpy FFT)."""
    fa = np.fft.rfft2(a.astype(np.float32))
    fb = np.fft.rfft2(b.astype(np.float32))
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9
    c = np.fft.irfft2(r, s=a.shape)
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    h, w = a.shape
    dy = iy if iy <= h // 2 else iy - h
    dx = ix if ix <= w // 2 else ix - w
    peak = float(c.max())
    return dy, dx, peak


def warp(img, dy, dx):
    """Geser gambar bilinear sebesar (dy, dx), isi tepi dengan replikasi."""
    h, w = img.shape[:2]
    ys = np.clip(np.rint(np.arange(h) - dy), 0, h - 1).astype(np.int32)
    xs = np.clip(np.rint(np.arange(w) - dx), 0, w - 1).astype(np.int32)
    return img[ys][:, xs]


def repair(path, info, drop_idx, out_path, radius=3):
    """
    Isi frame/baris rusak:
      - frame penuh hilang -> rata-rata dua frame bagus terdekat yang sudah di-warp
      - baris rusak -> temporal median dari frame bagus di sekitar
    Tidak mengarang tekstur baru: semua nilai berasal dari piksel yang benar-benar terekam.
    """
    w, h = info["width"], info["height"]
    fps = info["fps"]
    bad = set(drop_idx)

    ring = deque(maxlen=radius + 1)   # frame bagus terakhir
    pending = []                      # frame rusak yang menunggu tetangga sesudahnya
    wr = Writer(out_path, w, h, fps, crf=14, preset="medium")

    idx = -1
    for f in Reader(path, w, h, "rgb24"):
        idx += 1
        if idx % 32 == 0:
            _cek_cancel()
        if idx in bad:
            pending.append((idx, f))
            continue

        # frame bagus: seluruh rangkaian rusak sebelumnya diganti sekarang
        if pending:
            for (pi, pf) in pending:
                _fix(pf, pi, ring, f, wr, radius)
            pending = []

        ring.append((idx, f))
        wr.write(f)

    # ekor: dropout di akhir file, tidak ada frame bagus sesudahnya
    for (pi, pf) in pending:
        _fix(pf, pi, ring, None, wr, radius)

    wr.close()

    # audio tidak lewat jalur frame; ambil langsung dari sumber aslinya
    if info.get("has_audio"):
        tmp = out_path + ".a.mp4"
        subprocess.run([FFMPEG, "-y", "-v", "error", "-i", out_path, "-i", path,
                        "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "128k", tmp], check=True)
        os.replace(tmp, out_path)

    return out_path


def _fix(bad_frame, bad_idx, ring, next_good, wr, radius):
    """Bangun frame pengganti dari tetangga bagus."""
    prev_good = ring[-1][1] if ring else None
    if prev_good is None and next_good is None:
        wr.write(bad_frame)
        return

    cand = [f for (_, f) in list(ring)[-radius:]]

    if prev_good is not None and next_good is not None:
        # motion-compensated blend: warp dua arah lalu rata-rata
        pg = prev_good.astype(np.float32)
        ng = next_good.astype(np.float32)
        dy, dx, peak = phase_shift(pg.mean(axis=2), ng.mean(axis=2))
        if peak > 0.02:
            mid = (warp(pg, dy / 2.0, dx / 2.0) + warp(ng, -dy / 2.0, -dx / 2.0)) / 2.0
        else:
            mid = (pg + ng) / 2.0
    else:
        mid = (prev_good if prev_good is not None else next_good).astype(np.float32)

    if len(cand) >= 3:
        # di area yang tidak bergerak, median temporal lebih bersih dari blend
        med = np.median(np.stack([c.astype(np.float32) for c in cand]), axis=0)
        local = np.abs(np.stack([c.astype(np.float32) for c in cand]) - med).mean(axis=0).mean(axis=2)
        static = (local < 4.0)[..., None]
        mid = np.where(static, med, mid)

    wr.write(np.clip(mid, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- restore
def build_chain(info, grade, target_h=None, sharpen=0.0, denoise_override=None,
                deinterlace="auto", head_switch_lines=0, chroma_fix=False,
                fps_out=None, interpolate=True, crop=""):
    """Susun rantai filter ffmpeg dari hasil analisis.

    interpolate=False dipakai kalau frame generation dikerjakan modul lain
    (RIFE di PC GPU), supaya minterpolate yang mahal tidak ikut jalan.

    crop: potongan bingkai hitam (pillarbox) dari analyze()["crop"]. Wajib
    paling depan: 25% piksel rekaman Goggles 3 cuma bingkai hitam 240 px kiri
    kanan, dan kalau tidak dibuang semua filter di bawahnya mengerjakan
    pekerjaan sia-sia sambil merusak tepi gambar.
    """
    chain = []
    if crop:
        chain.append(crop)

    do_deint = deinterlace == "on" or (deinterlace == "auto" and info.get("interlaced"))
    if do_deint:
        chain.append("bwdif=mode=send_frame:parity=auto:deint=all")

    # band head-switching di bawah: isi dari baris terakhir yang masih benar
    if head_switch_lines and head_switch_lines > 0:
        chain.append(f"fillborders=bottom={int(head_switch_lines)}:mode=mirror")

    # chroma bleed: CVBS punya bandwidth chroma jauh lebih rendah -> geser/kaburkan
    if chroma_fix:
        chain.append("chromashift=cbh=-2:cbv=0:crh=2:crv=0")
        chain.append("smartblur=lr=1.2:ls=-0.6:lt=8")   # hanya area flat, tepi dibiarkan

    dn = denoise_override or grade["noise"]
    if dn == "heavy":
        chain.append("hqdn3d=3.0:3.0:6.0:6.0")
        chain.append("fftdnoiz=sigma=6:amount=0.7:block=16:overlap=0.5")
    elif dn == "medium":
        chain.append("hqdn3d=2.0:2.0:4.0:4.0")
        chain.append("fftdnoiz=sigma=4:amount=0.6:block=16:overlap=0.5")
    else:
        chain.append("hqdn3d=1.2:1.2:2.0:2.0")

    chain.append("removegrain=1")
    chain.append("eq=contrast=1.06:saturation=1.10:gamma=0.98")
    chain.append("curves=preset=lighter")

    if sharpen > 0:
        chain.append(f"cas=strength={max(0.0, min(1.0, sharpen)):.2f}")

    eff_h = info["height"]
    if crop:
        # Tinggi efektif setelah bingkai hitam dibuang: for 1920x1080 -> 1080.
        # Kalau tetap pakai info["height"], target 960 dianggap "tidak perlu
        # upscale" padahal tinggi asli gambar memang 1080.
        try:
            eff_h = int(crop.split("crop=")[1].split(":")[1])
        except (IndexError, ValueError):
            eff_h = info["height"]

    if target_h and target_h > eff_h:
        chain.append(f"scale=-2:{target_h}:flags=lanczos")

    if fps_out and interpolate:
        # frame generation: motion-compensated interpolation
        chain.append(f"minterpolate=fps={fps_out}:mi_mode=mci:mc_mode=obmc:"
                     f"me_mode=bidir:vsbmc=1")

    return ", ".join(chain)


def restore(src, info, grade, out_path, target_h=None, sharpen=0.0,
            fps_out=None, crf=17, preset="medium", denoise_override=None,
            deinterlace="auto", head_switch_lines=0, chroma_fix=False,
            on_progress=None, crop=""):
    """
    Filter chain yang dipilih dari hasil analisis.

    Default sengaja konservatif: sharpen 0 dan chroma_fix mati, karena uji
    terhadap ground truth bersih menunjukkan keduanya menurunkan skor
    (sharpen 0.6 -> SSIM 0.63; chroma_fix -> SSIM 0.63 vs 0.90 tanpa).
    Nyalakan manual hanya kalau mata bilang gambarnya memang terlalu lembek.
    """
    vf = build_chain(info, grade, target_h=target_h, sharpen=sharpen,
                     denoise_override=denoise_override, deinterlace=deinterlace,
                     head_switch_lines=head_switch_lines, chroma_fix=chroma_fix,
                     fps_out=fps_out, crop=crop)

    cmd = [FFMPEG, "-y", "-v", "error", "-i", src, "-vf", vf, "-progress", "pipe:1",
           "-nostats"]
    if info.get("has_audio"):
        # audio DVR ikut diselamatkan; kalau ada di sumber aslinya
        cmd += ["-map", "0:v:0", "-map", "0:a:0?", "-c:a", "aac", "-b:a", "128k"]
    cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path]

    dur = float(info.get("duration") or 0.0)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.stdout is not None:
        for line in proc.stdout:
            if on_progress and dur > 0 and line.startswith("out_time_us="):
                try:
                    done = int(line.split("=", 1)[1].strip()) / 1_000_000.0
                except ValueError:
                    continue
                on_progress(max(0.0, min(1.0, done / dur)))
    err = proc.stderr.read() if proc.stderr is not None else ""
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"restore gagal: {err.strip()[:500]}")
    return out_path, vf


# ---------------------------------------------------------------- compare
def quality(ref, test):
    """PSNR/SSIM pembanding; dipakai hanya saat ada ground truth."""
    out = {}
    for metric in ("psnr", "ssim"):
        cmd = [FFMPEG, "-v", "error", "-i", test, "-i", ref,
               "-lavfi", f"[0:v][1:v]{metric}", "-f", "null", "-"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        out[metric] = p.stderr.strip()[:200] or None
    return out


# ------------------------------------------------- universal GPU (encoder)
HW_CACHE_VERSION = 2

_HW_CANDIDATES = (
    # nama,        encoder,       args tambahan,                                  hwaccel decode
    ("nvidia", "h264_nvenc", ["-preset", "p6", "-multipass", "fullres",
                              "-rc", "vbr", "-cq", "16", "-b:v", "0"], "cuda"),
    ("amd", "h264_amf", ["-quality", "quality", "-rc", "cqp",
                         "-qp_i", "16", "-qp_p", "16"], "d3d11va"),
    ("intel", "h264_qsv", ["-preset", "veryslow", "-global_quality", "16"], "qsv"),
    ("cpu", "libx264", ["-preset", "fast", "-crf", "17"], None),
)


def _try_encoder(enc, extra):
    """Uji encoder dengan sumber dummy 0,2 detik. True kalau exit code 0."""
    cmd = [FFMPEG, "-v", "error", "-f", "lavfi", "-i", "nullsrc=s=256x256:d=0.2",
           "-c:v", enc] + list(extra) + ["-f", "null", "-"]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=60)
        return p.returncode == 0, p.stderr.decode(errors="ignore")[:200]
    except Exception as e:  # noqa: BLE001
        return False, str(e)[:200]


def _try_decode(hwaccel):
    cmd = [FFMPEG, "-v", "error", "-hwaccel", hwaccel, "-f", "lavfi",
           "-i", "nullsrc=s=256x256:d=0.2", "-f", "null", "-"]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=60).returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _hw_cache_default():
    """Lokasi cache encoder: %LOCALAPPDATA%\\DVRMagic (per mesin, bukan folder app).

    Cache di folder app ikut terbawa installer ke PC lain dan bisa read-only
    saat terpasang di Program Files.
    """
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
    if base:
        d = os.path.join(base, "DVRMagic")
        try:
            os.makedirs(d, exist_ok=True)
            return os.path.join(d, "hw_cache.json")
        except Exception:  # noqa: BLE001
            pass
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "hw_cache.json")


def detect_hardware_capabilities(cache_path=None, refresh=False):
    """Cek encoder/decoder GPU yang benar-benar jalan di mesin ini.

    Hasil disimpan sebagai cache JSON karena tiap uji butuh ~0,3 s x 4 kandidat.
    """
    cache_path = cache_path or _hw_cache_default()
    key = "v%d:%s" % (HW_CACHE_VERSION, FFMPEG)
    try:
        key += ":%d:%s" % (int(os.path.getmtime(FFMPEG)),
                           os.environ.get("COMPUTERNAME", ""))
    except Exception:  # noqa: BLE001
        pass
    if not refresh and os.path.exists(cache_path):
        try:
            with open(cache_path, encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("key") == key:
                return data
        except Exception:  # noqa: BLE001
            pass

    found = []
    for name, enc, extra, hwdec in _HW_CANDIDATES:
        ok, err = _try_encoder(enc, extra)
        item = {"name": name, "encoder": enc, "args": extra,
                "decode": hwdec, "ok": ok}
        if ok and hwdec:
            item["decode_ok"] = _try_decode(hwdec)
        elif ok:
            item["decode_ok"] = False
        if not ok:
            item["error"] = err
        found.append(item)

    usable = [f for f in found if f["ok"]]
    order = {"nvidia": 0, "amd": 1, "intel": 2, "cpu": 3}
    usable.sort(key=lambda f: order.get(f["name"], 9))
    best = usable[0] if usable else {"name": "cpu", "encoder": "libx264",
                                     "args": ["-preset", "fast", "-crf", "17"],
                                     "decode": None, "ok": True}
    data = {"key": key, "candidates": found, "best": best,
            "gpu": best["name"] in ("nvidia", "amd", "intel")}
    try:
        with open(cache_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1)
    except Exception:  # noqa: BLE001
        pass
    return data


# ------------------------------------------------- deteksi kedip (vektor)
def scan_corrupt(path, low_w=160, low_h=120, drop_thresh=0.35,
                 spike_ratio=2.5, roll_rows=12, chunk=240):
    """Cari frame rusak (kedip hitam/putih, static, roll) dengan NumPy vektor.

    Dekode versi kecil 160x120 grayscale (cepat, ~1 ms/frame), lalu bandingkan
    tiap frame dengan median 5 tetangganya:

      * luma turun/naik > drop_thresh dibanding median  -> kedip
      * gradien (high-frequency) > spike_ratio x median -> static semut
      * profil baris bergeser vertikal jauh             -> roll / v-sync

    Return dict: {"frames": [...], "runs": [[start, end], ...], "info": {...}}
    """
    from statistics import median

    info = probe(path)
    n = int(info.get("nb_frames") or 0)
    if n <= 0:
        n = int(info.get("duration") or 0) * int(round(float(info.get("fps") or 30)))

    cmd = [FFMPEG, "-v", "error", "-i", path,
           "-vf", f"scale={low_w}:{low_h}:flags=area,format=gray",
           "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    proc = _capture(cmd, timeout=1800)
    fs = low_w * low_h
    raw = proc.stdout
    n = len(raw) // fs
    arr = np.frombuffer(raw[: n * fs], np.uint8).reshape(n, low_h, low_w).astype(np.float32)

    luma = arr.mean(axis=(1, 2))
    gy = np.abs(np.diff(arr, axis=1)).mean(axis=(1, 2))
    gx = np.abs(np.diff(arr, axis=2)).mean(axis=(1, 2))
    hf = gy + gx

    bad = np.zeros(n, bool)
    reason = [""] * n
    med = np.zeros(n, np.float32)
    hfmed = np.zeros(n, np.float32)
    for i in range(n):
        if i % 64 == 0:
            _cek_cancel()
        lo, hi = max(0, i - 4), min(n, i + 5)
        neigh = np.concatenate([luma[lo:i], luma[i + 1:hi]])
        med[i] = np.median(neigh) if neigh.size else luma[i]
        nhf = np.concatenate([hf[lo:i], hf[i + 1:hi]])
        hfmed[i] = np.median(nhf) if nhf.size else hf[i]

    with np.errstate(divide="ignore", invalid="ignore"):
        drop = np.abs(luma - med) / np.maximum(med, 1e-3)
        spike = hf / np.maximum(hfmed, 1e-3)
    flash = (drop > drop_thresh) & (med > 4)
    static = (spike > spike_ratio) & (hf > 1.0)
    bad |= flash | static
    for i in np.nonzero(flash)[0]:
        reason[i] = "kedip"
    for i in np.nonzero(static & ~flash)[0]:
        reason[i] = "static"

    # roll / v-sync: frame yang jauh beda dari tetangga tapi mirip setelah digeser
    if roll_rows and n > 2:
        diff = np.abs(arr[1:] - arr[:-1]).mean(axis=(1, 2))
        cand = np.nonzero((diff > 22) & ~bad[1:])[0] + 1
        for i in cand[:200]:
            a, b = arr[i - 1], arr[i]
            base = float(np.abs(a - b).mean())
            best = base
            for s in (4, 8, 12, 16, 20):
                if s > roll_rows * 2:
                    break
                sh = np.roll(b, s, axis=0)
                best = min(best, float(np.abs(a - sh).mean()))
            if best < base * 0.55:
                bad[i] = True
                reason[i] = "roll"

    frames = [int(i) for i in np.nonzero(bad)[0]]
    runs = []
    for f in frames:
        if runs and f == runs[-1][1] + 1:
            runs[-1][1] = f
        else:
            runs.append([f, f])
    return {
        "frames": frames,
        "runs": runs,
        "info": {"frames": n, "low": [low_w, low_h],
                 "drop_thresh": drop_thresh, "spike_ratio": spike_ratio,
                 "luma_median": float(np.median(luma)) if n else 0.0,
                 "luma_p05": float(np.percentile(luma, 5)) if n else 0.0},
        "reason": {str(i): reason[i] for i in frames},
    }


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="Restorasi DVR FPV analog")
    ap.add_argument("input")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--no-repair", action="store_true", help="lewati perbaikan dropout")
    ap.add_argument("--denoise", choices=["light", "medium", "heavy"])
    ap.add_argument("--deinterlace", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--head-switch", type=int, default=None,
                    help="jumlah baris band bawah yang diperbaiki (default: hasil deteksi)")
    ap.add_argument("--no-chroma-fix", action="store_true",
                    help="(default sudah mati; flag ini disimpan untuk kompatibilitas)")
    ap.add_argument("--chroma-fix", action="store_true",
                    help="nyalakan koreksi chroma bleed CVBS (belum terkalibrasi)")
    ap.add_argument("--target-height", type=int, default=None)
    ap.add_argument("--fps-out", type=int, default=None, help="frame generation, mis. 60")
    ap.add_argument("--sharpen", type=float, default=0.0,
                    help="0 = mati (default, terukur lebih baik terhadap ground truth)")
    ap.add_argument("--crf", type=int, default=17)
    ap.add_argument("--workdir", default="/tmp/dvrmagic")
    args = ap.parse_args()

    os.makedirs(args.workdir, exist_ok=True)
    info = probe(args.input)
    rep = analyze(args.input)

    print(json.dumps({"probe": info, "analysis": {k: v for k, v in rep.items() if k != "info"}},
                     indent=2, default=str))
    if args.analyze_only:
        return

    base = os.path.splitext(os.path.basename(args.input))[0]
    out = args.output or os.path.join(args.workdir, f"{base}-restored.mp4")

    src = args.input
    if not args.no_repair and rep["dropout_frames"]:
        fixed = os.path.join(args.workdir, f"{base}-fixed.mp4")
        print(f"[repair] {len(rep['dropout_frames'])} frame rusak -> {fixed}", file=sys.stderr)
        repair(args.input, info, rep["dropout_frames"], fixed)
        src = fixed

    path, vf = restore(src, info, rep["grade"], out,
                       target_h=args.target_height, sharpen=args.sharpen,
                       fps_out=args.fps_out, crf=args.crf, denoise_override=args.denoise,
                       deinterlace=args.deinterlace,
                       head_switch_lines=(args.head_switch if args.head_switch is not None
                                          else rep["head_switch_lines"]),
                       chroma_fix=args.chroma_fix and not args.no_chroma_fix)
    print(f"[restore] {vf}", file=sys.stderr)
    print(f"[done] {path}")


if __name__ == "__main__":
    main()
