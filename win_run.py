#!/usr/bin/env python3
"""DVR Magic — restorasi rekaman FPV analog di PC sendiri.

Frame generation RIFE 4.7 lewat ONNX Runtime (CUDA / DirectML / CPU), jadi
jalan di NVIDIA, AMD Radeon, maupun Intel Arc tanpa memasang CUDA Toolkit.

Isi folder: dvr_core.py, gpu_rife.py, osd.py, ckpts/rife49_fp16.onnx,
            dan ffmpeg.exe + ffprobe.exe di ..\\ffmpeg\\bin

GUI: dobel klik exe. CLI: python win_run.py --cli in.avi --preset maksimal
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser

try:                       # sembunyikan jendela console proses anak (Windows)
    import nowin           # noqa: F401
except Exception:          # noqa: BLE001
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
APPDIR = HERE
APP_VERSION = "1.1.10"          # samakan dengan #define Versi di build/dvrmagic.iss
_BACKEND_HONEST = {}            # memo hasil backend_honest()
_STATUS_MEMO = {}              # memo cuda_pack.status_gpu()
CHANNEL_URL = "https://www.youtube.com/@masteguhaja"
# Donasi. Isi salah satu atau keduanya; tombol donasi menyesuaikan otomatis.
#   DONATE_URL    -> jalur Indonesia (Saweria/Trakteer: QRIS, GoPay, OVO, Dana)
#   DONATE_PAYPAL -> jalur luar negeri (https://paypal.me/namamu)
# Kalau dua-duanya kosong: jatuh ke QRIS lokal (qris.txt), lalu ke satu baris log.
DONATE_URL = "https://saweria.co/masteguhaja"
DONATE_PAYPAL = "https://paypal.me/balitravel"
# Blok transfer BCA: HANYA ditampilkan di bahasa Indonesia (pengguna luar negeri
# tidak bisa transfer ke BCA). Nomor rekening diambil dari STRINGS["id"].
BCA_NO = "6930264839"
BCA_NAME = "Teguh Samodra G"
# Slot donasi internasional untuk mode English (Buy Me a Coffee / Ko-fi).
# Kosong = tampil catatan "segera hadir" dari STRINGS["en"]["don_intl_note"].
DONATE_INTL = ""
# Tautan kecil di panel Tentang/Donasi; browser hanya dibuka kalau diklik.
PROJECT_URL = "https://tourkarimunjawa.com"

GPU_PRESETS = ("maksimal", "stabil")
if getattr(sys, "frozen", False):          # exe PyInstaller
    HERE = os.path.dirname(os.path.abspath(sys.executable))   # bisa ditulis
    APPDIR = getattr(sys, "_MEIPASS", HERE)                   # aset bundel
sys.path.insert(0, APPDIR)

# pre  : filter di resolusi sumber, sebelum frame generation
# scale: tinggi target setelah frame generation
# cas  : Contrast Adaptive Sharpen, satu-satunya penajam di hilir
# fps  : fps keluar, None = sama dengan sumber
# rife_hi: jalankan RIFE di resolusi target (frame sisipan lebih tajam)
_ATA = "atadenoise=0a=0.02:0b=0.04:1a=0.02:1b=0.04:2a=0.02:2b=0.04"
PRESETS = {
    "cepat": {"pre": "hqdn3d=1.0:1.0:2.0:2.0", "scale": None, "fps": None,
              "cas": 0.0, "crf": 16, "cq": 20, "gen_sharpen": 0.0},
    "seimbang": {"pre": _ATA, "scale": 720, "fps": None,
                 "cas": 0.45, "crf": 16, "cq": 18, "gen_sharpen": 0.3},
    "maksimal": {"pre": _ATA, "scale": 960, "fps": 60,
                 "cas": 0.60, "crf": 15, "cq": 16, "rife_hi": True,
                 "gen_sharpen": 0.35, "sr": True, "streak": True,
                 "sparkle": True, "grade_adaptive": True, "s_curve": True,
                 "us_size": 13, "us_amt": 1.00},
    "stabil": {"pre": _ATA, "scale": 960, "fps": 60,
               "cas": 0.60, "crf": 15, "cq": 16, "rife_hi": True,
               "gen_sharpen": 0.35, "sr": True, "streak": True,
               "sparkle": True, "grade_adaptive": True, "s_curve": True,
               "us_size": 13, "us_amt": 1.00,
               "stab": True, "stab_smooth": 20, "stab_shakiness": 7},
}

GRADE = "eq=saturation=1.06"
DEINT = "bwdif=mode=send_frame:parity=auto:deint=interlaced"
DEFAULT_CUT = 0.38
LEVEL_LO, LEVEL_HI = 6, 249       # target p2 / p98 setelah regangan


def measure_levels(src, pre, n=24, log=print):
    """Ukur p2/p98 luma SETELAH rantai pre (denoise ikut menurunkan kontras).

    Denoise rata-rata menurunkan simpangan baku 8 poin; menebak nilainya salah.
    Jadi ambil ~24 frame merata, lewatkan rantai pre, hitung persentil asli.
    """
    import numpy as np
    info = core.probe(src)
    total = int(info.get("frames") or info.get("nb_frames") or 0)
    if total < 4:
        return None
    step = max(total // n, 1)
    cmd = [core.FFMPEG, "-v", "error", "-i", src, "-vf",
           "select='not(mod(n\\,%d))',%s,format=gray" % (step, pre),
           "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    w, h = int(info["width"]), int(info["height"])
    nf = len(raw) // max(w * h, 1)
    if nf < 2:
        return None
    a = np.frombuffer(raw[: nf * w * h], np.uint8).reshape(nf, h, w)
    lo, hi = np.percentile(a, (2, 98))
    return float(lo), float(hi), nf


def adaptive_grade(src, pre, log=print):
    """Regangkan p2..p98 ke 6..249. Kalau rentang sudah lebar, regangan ringan."""
    m = None
    try:
        m = measure_levels(src, pre, log=log)
    except Exception as e:  # noqa: BLE001
        log(t("lg_level_fail") % str(e)[:80])
    if not m:
        return GRADE
    lo, hi, nf = m
    if hi - lo < 40:                   # rekaman nyaris rata: jangan dipaksa
        log(t("lg_level_narrow") % (lo, hi))
        return GRADE
    a = max(min((LEVEL_LO - lo) / 255.0, 0.10), 0.0)
    b = min(max((LEVEL_HI - hi) / 255.0, -0.10), 0.0)
    x1 = max(lo / 255.0, 0.02)
    x2 = min(hi / 255.0, 0.98)
    y1 = max(x1 + a, 0.005)
    y2 = min(x2 + b, 0.995)
    if y2 - y1 < 0.05:
        return GRADE
    g = ("curves=all='0/0 %.3f/%.3f %.3f/%.3f 1/1',eq=saturation=1.06"
         % (x1, y1, x2, y2))
    log(t("lg_level")
        % (lo, y1 * 255, hi, y2 * 255, nf))
    return g


def ensure_ffmpeg():
    """Cari ffmpeg.exe: PATH, lalu ..\\ffmpeg\\bin, lalu folder skrip."""
    import shutil
    p = shutil.which("ffmpeg")
    if p:
        return os.path.dirname(p)
    for cand in (os.path.join(HERE, "..", "ffmpeg", "bin"),
                 os.path.join(HERE, "ffmpeg", "bin"),
                 os.path.join(HERE, "..", "..", "ffmpeg", "bin"),
                 os.path.join(APPDIR, "ffmpeg", "bin")):
        cand = os.path.abspath(cand)
        if os.path.exists(os.path.join(cand, "ffmpeg.exe")):
            os.environ["PATH"] = cand + os.pathsep + os.environ.get("PATH", "")
            return cand
    raise SystemExit("ffmpeg.exe tidak ditemukan. Taruh di folder ffmpeg\\bin sebelah skrip ini.")


FFBIN = ensure_ffmpeg()
import dvr_core as core  # noqa: E402  (butuh ffmpeg di PATH dulu)
import bahasa  # noqa: E402
t = bahasa.t
import gpu_rife as rife_mod  # noqa: E402
try:
    import cuda_pack  # noqa: E402
    # Daftarkan <app>\cuda dan %LOCALAPPDATA%\DVRMagic\cuda SEBELUM sesi ORT
    # dibuat, supaya CUDA Pack yang dipasang pengguna benar-benar terpakai.
    cuda_pack.daftarkan_dll_path()
except Exception:                                            # noqa: BLE001
    cuda_pack = None


# --------------------------------------------------------------- hardware ---
def _hw_cache_path():
    """Cache hardware di %LOCALAPPDATA%\\DVRMagic, bukan di folder app.

    Folder app bisa read-only (Program Files) dan, yang lebih penting, file apa pun
    di folder app ikut terbawa installer ke mesin lain — itu yang dulu membuat
    laptop Intel UHD menampilkan RTX 4070 Ti + i5-14400 + RAM 31 GB milik PC build.
    """
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or HERE
    d = os.path.join(base, "DVRMagic")
    try:
        os.makedirs(d, exist_ok=True)
    except Exception:                                        # noqa: BLE001
        return os.path.join(HERE, "hw_pc.json")
    return os.path.join(d, "hw_pc.json")


def _machine_id():
    """ID unik instalasi Windows (MachineGuid); fallback ke COMPUTERNAME.

    COMPUTERNAME bisa kembar (dua laptop 'DESKTOP-XXXX'), MachineGuid tidak.
    """
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SOFTWARE\Microsoft\Cryptography") as k:
            guid, _ = winreg.QueryValueEx(k, "MachineGuid")
            if guid:
                return str(guid)
    except Exception:                                        # noqa: BLE001
        pass
    return os.environ.get("COMPUTERNAME", "")


def hw_info():
    """CPU / RAM / GPU untuk footer (di-cache per mesin di %LOCALAPPDATA%)."""
    cache = _hw_cache_path()
    mid = _machine_id()
    # sisa file cache lama di folder app (dulu ikut terbawa installer) — buang
    _legacy = os.path.join(HERE, "hw_pc.json")
    if os.path.abspath(_legacy) != os.path.abspath(cache) and os.path.exists(_legacy):
        try:
            os.remove(_legacy)
        except Exception:                                    # noqa: BLE001
            pass
    try:
        with open(cache, encoding="utf-8") as fh:
            d = json.load(fh)
    except Exception:                                        # noqa: BLE001
        d = {}
    if d.get("machine") != mid:                                # cache mesin lain
        d = {}
    if d.get("cpu") and d.get("ram_gb") and d.get("gpu_name"):
        return d
    ps = ("$c = Get-CimInstance Win32_Processor | Select-Object -First 1; "
          "$s = Get-CimInstance Win32_ComputerSystem; "
          "$v = (Get-CimInstance Win32_VideoController).Name -join ';'; "
          "'{0}|{1}|{2}' -f $c.Name, $s.TotalPhysicalMemory, $v")
    try:
        p = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, text=True, timeout=60)
        line = [l for l in (p.stdout or "").splitlines() if l.strip()]
        line = line[-1] if line else ""
    except Exception:  # noqa: BLE001
        line = ""
    cpu, ram, gpu = (line.split("|") + ["", "", ""])[:3] if line else ("", "", "")
    cpu = cpu.strip()
    # Semua adapter (laptop = Intel UHD + NVIDIA). Pilih kartu diskrit dulu,
    # adapter "Microsoft Basic" / Remote Display diabaikan.
    names = [x.strip() for x in gpu.split(";") if x.strip()]
    names = [x for x in names if "microsoft basic" not in x.lower()
             and "remote display" not in x.lower()]
    def _rank(x):
        low = x.lower()
        if "nvidia" in low or "geforce" in low or "rtx" in low or "quadro" in low:
            return 0
        if "amd" in low or "radeon" in low:
            return 1
        if "intel" in low:
            return 2
        return 3
    gpu = sorted(names, key=_rank)[0] if names else ""
    try:
        ram_gb = round(int(ram.strip()) / (1024 ** 3))
    except Exception:  # noqa: BLE001
        ram_gb = 0
    if cpu:
        d["cpu"] = cpu
    if ram_gb:
        d["ram_gb"] = ram_gb
    if gpu:
        d["gpu_name"] = gpu
    if mid:
        d["machine"] = mid
    try:
        with open(cache, "w", encoding="utf-8") as fh:
            json.dump(d, fh, indent=1)
    except Exception:  # noqa: BLE001
        pass
    return d


def gpu_name():
    """Nama kartu grafis untuk ditampilkan di GUI (di-cache)."""
    return hw_info().get("gpu_name") or ""


def cpu_ram_label():
    """Satu baris ringkas CPU + RAM untuk footer."""
    d = hw_info()
    cpu = (d.get("cpu") or "CPU tidak terdeteksi").strip()
    ram = d.get("ram_gb")
    return "CPU: %s  ·  RAM: %s GB" % (cpu, ram) if ram else "CPU: %s" % cpu


def status_gpu_cached():
    """cuda_pack.status_gpu() sekali saja (uji sesi CUDA cukup berat)."""
    if "v" not in _STATUS_MEMO:
        _STATUS_MEMO["v"] = cuda_pack.status_gpu() if cuda_pack is not None else None
    return _STATUS_MEMO["v"]


def backend_honest():
    """Nama backend RIFE yang jujur: 'CUDA' hanya kalau sesi CUDA benar-benar jalan.

    backend_name() cuma melihat daftar provider yang terdaftar; di PC tanpa CUDA
    Pack itu tetap 'CUDA' walau sesi jatuh ke CPU. Hasil dicek sekali lalu di-memo.
    """
    if "v" in _BACKEND_HONEST:
        return _BACKEND_HONEST["v"]
    v = rife_mod.backend_name()
    try:
        # Hanya nama "CUDA" yang perlu diverifikasi; DirectML/CPU biarkan.
        st = status_gpu_cached()
        if v == "CUDA" and st:
            if not st.get("cuda_aktif"):
                v = "CUDA (belum aktif)" if st.get("ada_gpu_nvidia") else "CPU"
    except Exception:                                        # noqa: BLE001
        pass
    _BACKEND_HONEST["v"] = v
    return v


def hardware():
    """(caps, label) — caps dari deteksi encoder ffmpeg, label untuk GUI."""
    caps = core.detect_hardware_capabilities()
    backend = backend_honest()
    enc = caps["best"]
    label = "%s  ·  %s + %s" % (("GPU: %s" % gpu_name()) if gpu_name()
                               else t("gpu_none"), backend, enc["encoder"])
    return caps, label


# ------------------------------------------------------------- safe naming ---
def get_safe_output_path(path):
    """Jangan pernah menimpa file yang sudah ada: _1, _2, dst."""
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    i = 1
    while os.path.exists("%s_%d%s" % (base, i, ext)):
        i += 1
    return "%s_%d%s" % (base, i, ext)


def default_output(src):
    base = os.path.splitext(os.path.basename(src))[0]
    out = os.path.join(os.path.dirname(os.path.abspath(src)), base + "_enhanced.mp4")
    return get_safe_output_path(out)


# --------------------------------------------------------------- ffmpeg io ---
def _probe_dims(src, vf):
    cmd = [core.FFMPEG, "-hide_banner", "-nostats", "-i", src, "-vf", vf + ",showinfo",
           "-frames:v", "1", "-f", "null", "-"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    for line in p.stderr.splitlines():
        i = line.find(" s:")
        if i > 0:
            wh = line[i + 3:].split()[0]
            if "x" in wh:
                w, h = wh.split("x")[:2]
                return int(w), int(h)
    raise SystemExit("tidak bisa membaca ukuran frame hasil filter")


def _mux(src, video, out_path):
    """Gabung video hasil proses dengan audio asli rekaman."""
    cmd = [core.FFMPEG, "-v", "error", "-i", video, "-i", src, "-map", "0:v:0",
           "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
           "-shortest", "-movflags", "+faststart", "-y", out_path]
    subprocess.run(cmd, check=True)
    return out_path


def _ff_path(path):
    """Path Windows -> aman dipakai di dalam string filter ffmpeg.

    Wajib dibungkus kutip tunggal: tanpa kutip, ffmpeg membaca "C:" diikuti
    garis miring sebagai pemisah opsi dan gagal membuka berkas. Diuji di PC render: tanpa kutip
    rc=1 ("Error opening output file -"), dengan kutip rc=0 dan .trf terbentuk.
    """
    return "'%s'" % path.replace("\\", "/").replace(":", "\\:")


def stab_detect(src, trf, log=print, shakiness=7):
    """Lolos 1 stabilisasi: catat gerakan tiap frame ke file .trf.

    Dijalankan pada frame yang sudah di-deinterlace supaya vektor geraknya sama
    dengan yang nanti ditransformasi. Tanpa tahap ini vidstabtransform tidak
    punya data dan justru menambah goyang.
    """
    log(t("lg_stab_map"))
    vf = "%s,vidstabdetect=shakiness=%d:accuracy=15:result=%s" % (
        DEINT, int(shakiness), _ff_path(trf))
    r = subprocess.run([core.FFMPEG, "-v", "error", "-y", "-i", src,
                        "-vf", vf, "-f", "null", "-"], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(trf):
        raise RuntimeError("vidstabdetect gagal: " + (r.stderr or "")[-200:])
    return trf


def _trf_frames(trf):
    """USANG: .trf ffmpeg baru berformat biner TRF1, hitung baris = angka sampah.

    Jangan dipakai untuk melaporkan jumlah frame; pakai `info["frames"]`.
    """
    try:
        with open(trf, "r", encoding="utf-8", errors="replace") as f:
            return sum(1 for ln in f if ln.strip() and not ln.lstrip().startswith("#"))
    except OSError:
        return 0


def _pre_chain(info, rep, p, grade=None, trf=None):
    """Crop bingkai hitam -> deinterlace -> perbaiki band head-switch -> denoise -> stabilkan -> grade."""
    chain = []
    # Rekaman DVR Goggles 3 = write-back panel 16:9 berisi gambar 4:3: 240 px
    # kiri dan kanan hitam murni. Dibuang paling depan supaya denoise, stabilizer
    # dan upscale tidak menghabiskan 25% waktu untuk piksel mati.
    crop = rep.get("crop") or ""
    if crop:
        chain.append(crop)
    chain.append(DEINT)
    lines = rep.get("head_switch_lines", 0)
    if lines and lines > 0:
        chain.append("fillborders=bottom=%d:mode=mirror" % int(lines))
    chain.append(p["pre"])
    if trf:
        # optzoom=1: zoom adaptif supaya tidak ada bingkai hitam, ukuran frame tetap
        chain.append("vidstabtransform=input=%s:smoothing=%d:optzoom=1:"
                     "zoomspeed=0.05:interpol=bicubic:tripod=0"
                     % (_ff_path(trf), int(p.get("stab_smooth", 20))))
    chain.append(grade or GRADE)
    return ", ".join(chain)


S_CURVE = "curves=all='0/0 0.30/0.26 0.70/0.76 1/1'"


def _post_chain(p, w, h, with_scale=True, sr=False, sar_out=1.0):
    """Rantai akhir. SR selalu butuh satu tahap unsharp sebelum cas.

    Terukur pada frame uji (bench_variant.py): SR saja tepi 48,3 (lebih lembek
    dari lanczos 55,7). SR + unsharp 0.9 + cas 0.6 -> tepi 68,3, noise 1,67
    (lanczos+cas 57,7 / 2,29). S-curve mengembalikan kontras yang hilang:
    std 72,2 -> 79,1 tanpa memotong hitam (p2 tetap 5).
    """
    chain = []
    if with_scale:
        chain.append("scale=%d:%d:flags=lanczos+accurate_rnd+full_chroma_int" % (w, h))
        # Skala berubah -> piksel anamorfik dinormalkan ke kotak (SAR 1).
        # Ukuran TIDAK berubah (profil cepat) -> SAR sumber dipertahankan,
        # kalau dipaksa 1 klip 640x240 SAR 1:2 tampil 8:3 dan NTSC 720x480 3:2.
        if abs(float(sar_out) - 1.0) < 1e-4:
            chain.append("setsar=1")
        else:
            from fractions import Fraction
            fr = Fraction(float(sar_out)).limit_denominator(100)
            chain.append("setsar=%d/%d" % (fr.numerator, fr.denominator))
    if sr:
        chain.append("unsharp=%d:%d:%.2f:%d:%d:0.0" % (
            p.get("us_size", 5), p.get("us_size", 5), p.get("us_amt", 0.9),
            p.get("us_size", 5), p.get("us_size", 5)))
    if p.get("cas", 0) > 0:
        chain.append("cas=strength=%.2f" % p["cas"])
    if sr and p.get("s_curve"):
        chain.append(S_CURVE)
    return ", ".join(chain)


def _torch_cuda_ok():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def _encode_args(caps, p, enc="auto"):
    """Encoder sesuai hasil deteksi: NVENC / AMF / QSV / x264."""
    best = caps["best"]
    kind = best["name"]
    if enc == "cpu":
        kind = "cpu"
    if enc == "gpu" and kind == "cpu":
        kinds = [c["name"] for c in caps["candidates"] if c["ok"] and c["name"] != "cpu"]
        kind = kinds[0] if kinds else "cpu"

    if kind == "nvidia":
        # Preset bisa diturunkan lewat env kalau encode jadi leher botol (default p6).
        nv_preset = os.environ.get("DVR_NVENC_PRESET", "p6").strip() or "p6"
        nv_mp = os.environ.get("DVR_NVENC_MULTIPASS", "fullres").strip()
        extra = ["-multipass", nv_mp] if nv_mp and nv_mp != "off" else []
        return ["-c:v", "h264_nvenc", "-preset", nv_preset] + extra + [
                "-rc", "vbr", "-cq", str(p.get("cq", 16)), "-b:v", "0",
                "-maxrate", "140M", "-bufsize", "280M", "-tune", "hq",
                "-pix_fmt", "yuv420p"]
    if kind == "amd":
        q = str(p.get("cq", 16))
        return ["-c:v", "h264_amf", "-quality", "quality", "-rc", "cqp",
                "-qp_i", q, "-qp_p", q, "-pix_fmt", "yuv420p"]
    if kind == "intel":
        return ["-c:v", "h264_qsv", "-preset", "veryslow",
                "-global_quality", str(p.get("cq", 16)), "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "fast", "-crf", str(p.get("crf", 16)),
            "-x264-params", "aq-mode=3:aq-strength=0.9:psy-rd=1.10,0.20:deblock=-1,-1",
            "-pix_fmt", "yuv420p"]


# ----------------------------------------------------------------- pipeline ---
def _mmss(sec):
    sec = max(0, int(round(sec)))
    return "%02d:%02d" % (sec // 60, sec % 60)


def _encode_single(src, fixed, vf, enc_args, vtmp, info, log, progress):
    """Encode satu pass (tanpa frame generation) dengan progres nyata.

    ffmpeg -progress menulis out_time_us tiap ~0,5 s, jadi persentase dan ETA
    dihitung dari durasi yang benar-benar sudah ditulis, bukan tebakan.
    """
    dur = float(info.get("duration") or 0)
    cmd = [core.FFMPEG, "-v", "error", "-nostats", "-progress", "pipe:1",
           "-i", fixed, "-vf", vf] + enc_args + ["-an", "-y", vtmp]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         text=True, bufsize=1)
    t_enc = time.time()
    try:
        for line in p.stdout:
            core._cek_cancel()
            line = line.strip()
            if not progress or dur <= 0:
                continue
            if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                try:
                    sec = int(line.split("=", 1)[1]) / 1e6
                except ValueError:
                    continue
                pct = min(99.0, 100.0 * sec / dur)
                el = time.time() - t_enc
                eta = (el / sec) * max(dur - sec, 0) if sec > 0.2 else 0
                progress(pct, "Processing: %.0f%% | ETA %s" % (pct, _mmss(eta)))
    finally:
        if p.poll() is None:
            p.kill()
        p.stdout.close()
        p.wait()
    if p.returncode != 0:
        raise SystemExit("encode gagal (exit %d)" % p.returncode)


def pipeline(src, out_path, preset="maksimal", log=print, enc="auto", osd_on=False,
             cut_thresh=DEFAULT_CUT, progress=None, do_repair=False, hwdec="auto",
             pipe="auto", rife_at="auto", cas_at="post"):
    """scan -> (opsional repair/OSD) -> denoise -> RIFE -> upscale+cas -> encode -> mux.

    pipe: format frame yang dikirim ke encoder dalam memori (rgb24 / yuv420p).
    """
    p = PRESETS[preset]
    t0 = time.time()
    out_path = get_safe_output_path(out_path)
    if os.path.abspath(out_path) == os.path.abspath(src):
        raise SystemExit("output tidak boleh menimpa file sumber")

    workdir = os.path.join(os.path.dirname(os.path.abspath(out_path)), "_work")
    os.makedirs(workdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(out_path))[0]

    core._cek_cancel()
    scan = core.scan_corrupt(src)
    dropped = scan["frames"]
    log(t("lg_frames") % (
        scan["info"]["frames"], len(dropped), len(scan["runs"])))
    if dropped:
        log(t("lg_broken") + ", ".join("%d-%d" % (a, b) if a != b else str(a)
                                   for a, b in scan["runs"][:12]) +
            (" ..." if len(scan["runs"]) > 12 else ""))

    info = core.probe(src)
    core._cek_cancel()
    try:
        rep = core.analyze(src, sample_max=400)
        grade = rep["grade"]
        log(t("lg_grade") %
            (grade.get("noise"), grade.get("motion"), rep.get("head_switch_lines")))
    except core.Dibatalkan:
        raise
    except Exception as e:  # noqa: BLE001
        log(t("lg_grade_fail") % str(e)[:80])
        rep = {"grade": {}, "head_switch_lines": 0}

    fixed = src
    if do_repair and dropped:
        fixed = os.path.join(workdir, base + "-fixed.mp4")
        log(t("lg_repair"))
        core.repair(src, info, dropped, fixed)
        dropped = []

    if osd_on:
        try:
            import osd as osdmod
            osdmod.FFMPEG = core.FFMPEG
            osdmod.FFPROBE = core.FFPROBE
            log(t("lg_osd_detect"))
            mask, oinfo = osdmod.detect(fixed)
            log(t("lg_osd_found") % (oinfo["coverage"], oinfo["components"]))
            if oinfo["coverage"] > 0.05:
                clean = os.path.join(workdir, base + "-noosd.mp4")
                osdmod.apply(fixed, mask, clean, log=log)
                fixed = clean
        except Exception as e:  # noqa: BLE001
            log(t("lg_osd_fail") + str(e)[:200])

    trf = None
    if p.get("stab"):
        trf = os.path.join(workdir, base + "-stab.trf")
        try:
            stab_detect(fixed, trf, log=log,
                        shakiness=p.get("stab_shakiness", 7))
            log(t("lg_stab_done")
                % int(scan["info"]["frames"]))
        except core.Dibatalkan:
            raise
        except Exception as e:  # noqa: BLE001
            log(t("lg_stab_fail") % str(e)[:120])
            trf = None

    fps_in = float(info.get("fps") or 30)
    fps_out = p["fps"] or fps_in
    interp = fps_out > fps_in + 0.5
    sw, sh = int(info["width"]), int(info["height"])
    # Ukuran SETELAH crop pillarbox. Rekaman Goggles 3 1920x1080 berisi gambar
    # 1440x1080 di tengah; kalau ukuran target masih dihitung dari 1920, apakah
    # upscale perlu ditentukan dari angka yang salah (960 < 1080 -> dianggap
    # tidak perlu upscale, lalu gambar 1440x1080 di-encode apa adanya).
    crop_f = rep.get("crop") or ""
    if crop_f.startswith("crop="):
        try:
            cw, ch = crop_f[5:].split(":")[:2]
            sw, sh = int(cw), int(ch)
        except (ValueError, IndexError):
            pass
    if p["scale"] and p["scale"] > sh:
        # Lebar target dihitung dari lebar TAMPILAN (SAR ikut), bukan lebar piksel.
        # Rekaman DVR analog sering anamorfik (640x240 SAR 1:2): pakai sw mentah
        # menghasilkan 2560x960 untuk klip 4:3.
        sar = float(info.get("sar") or 1.0)
        w = int(round(sw * sar * p["scale"] / sh / 2) * 2)
        h = int(round(p["scale"] / 2) * 2)
    else:
        w, h = sw - sw % 2, sh - sh % 2
    # SAR keluaran: kalau ukuran berubah -> kotak (1). Kalau ukuran tetap
    # (profil cepat) -> ikuti SAR tampilan sumber. AVI NTSC 720x480 sering
    # tanpa flag SAR (terbaca 1:1 = 3:2); DAR aslinya 4:3 -> pakai 8:9.
    sar_src = float(info.get("sar") or 1.0)
    if abs(sar_src - 1.0) < 1e-4 and (sw, sh) == (720, 480):
        sar_src = 8.0 / 9.0
    sar_out = sar_src if (w, h) == (sw, sh) else 1.0
    # Geometri model fusi x4v3 (4:3) diutamakan kalau ada untuk ukuran sumber
    # dengan tinggi target: 720x480 SAR 1:1 -> hitungan mentah 1440x960 (3:2),
    # padahal NTSC 720x480 DAR aslinya 4:3 dan model fusi 720x480->1280x960
    # tersedia. Tanpa ini jalur fusi tak pernah kepakai di klip 720x480.
    if p.get("scale") and (w, h) != (sw, sh):
        try:
            import sr as _srm
            _alt = _srm.find_fused_by_height((sw, sh), h, aspect=w / float(h))
            if _alt and tuple(_alt[2]) != (w, h):
                w, h = int(_alt[2][0]), int(_alt[2][1])
                log(t("lg_fused_geom") % (sw, sh, w, h))
        except Exception:                                  # noqa: BLE001
            pass
    # Rute SR/RIFE. "target"=U1 (SR lalu RIFE), "source"=U2 (RIFE di resolusi
    # sumber, SR sesudahnya), "auto" memilih dari biaya terukur (auto_route).
    want_sr = bool(p.get("sr")) and bool(p.get("rife_hi"))
    if rife_at == "auto" and want_sr:
        rife_at = rife_mod.auto_route(sw, sh, w, h) if interp else "target"
    hi = bool(p.get("rife_hi")) and interp and rife_at != "source"
    grade = GRADE
    if p.get("grade_adaptive"):
        base_pre = _pre_chain(info, rep, p, grade=GRADE, trf=trf).replace(
            "," + GRADE, "").replace(GRADE, "")
        grade = adaptive_grade(fixed, base_pre.strip(", "), log=log)
    pre = _pre_chain(info, rep, p, grade=grade, trf=trf)
    # SR menggantikan upscale ffmpeg; tanpa interpolasi (mis. klip 59,94 fps)
    # RIFE tidak membangkitkan frame, tapi SR tetap boleh jalan.
    use_sr = want_sr and ((w, h) != (sw, sh) or hi)
    sr_after = use_sr and rife_at == "source" and interp
    sr_fused = None
    if use_sr:
        import sr as sr_mod
        sr_fused = sr_mod.find_fused((sw, sh), (w, h))
    # Fallback x2: kalau hasil 2x tidak sama dengan target, sisa pembesaran di ffmpeg
    sr_mismatch = (use_sr and not sr_after and sr_fused is None
                   and (sw * 2 != w or sh * 2 != h))
    post = _post_chain(p, w, h, with_scale=not hi or sr_mismatch, sr=use_sr,
                       sar_out=sar_out)
    rw, rh = (w, h) if hi else (sw - sw % 2, sh - sh % 2)

    caps, hwlabel = hardware()
    if pipe == "auto":
        # yuv420p hanya menang kalau konversinya di GPU; kalau tidak, biar ffmpeg
        # yang mengonversi (rgb24) karena NumPy lebih lambat dari swscale.
        pipe = "yuv420p" if _torch_cuda_ok() else "rgb24"
    enc_args = _encode_args(caps, p, enc)
    log(hwlabel)
    log("filter: " + pre)
    log(t("lg_output") % (w, h, fps_out, enc_args[1]))

    # ---- jalur tanpa RIFE: cukup satu proses ffmpeg -----------------------
    need_rife = interp or bool(dropped) or use_sr
    if not need_rife:
        vtmp = os.path.join(workdir, base + "-video.mp4")
        log(t("lg_enc_direct"))
        _encode_single(src, fixed, pre + "," + post, enc_args, vtmp, info, log, progress)
        core._cek_cancel()
        out = _mux(src, vtmp, out_path)
        log(t("lg_enc_done") % (time.time() - t0))
        return out

    # ---- decode -> RIFE -> encode ---------------------------------------
    hw = []
    if hwdec != "off":
        dec_name = caps["best"].get("decode")
        if dec_name and caps["best"].get("decode_ok"):
            hw = ["-hwaccel", dec_name]
            log(t("lg_decode_gpu") % dec_name)
        else:
            log(t("lg_decode_sw"))
    cas_pre = bool(p.get("cas", 0)) and cas_at == "pre"
    pre_rife = pre
    sr_obj = None
    streak_obj = None
    sparkle_obj = None
    if use_sr:
        if sr_fused is not None:
            sr_obj = sr_mod.FusedSR(sr_fused)
            log("SR fusi x4v3: %dx%d -> %dx%d" % (sw, sh, w, h))
        else:
            import enhance
            sr_obj = enhance.SR()
        log(t("lg_sr") % (os.path.basename(sr_obj.path),
                          sr_obj.providers[0]))
        rw, rh = sw - sw % 2, sh - sh % 2     # baca di resolusi sumber, SR yang membesarkan
        if rife_at == "source":
            log("Frame generation: U2 RIFE %dx%d -> SR %dx%d" % (rw, rh, w, h))
        else:
            log("Frame generation: U1 SR %dx%d -> %dx%d, RIFE di %dx%d" % (rw, rh, w, h, w, h))
    elif hi:
        pre_rife = pre + ",scale=%d:%d:flags=lanczos+accurate_rnd+full_chroma_int" % (w, h)
        log(t("lg_fg_target") % (w, h))
    else:
        log(t("lg_fg_source") % (rw, rh))
    if p.get("streak") or p.get("sparkle"):
        import enhance
    if p.get("streak"):
        streak_obj = enhance.StreakFix()
        log(t("lg_streak"))
    if p.get("sparkle"):
        sparkle_obj = enhance.SparkleFix()
        log(t("lg_grain"))
    if cas_pre:
        pre_rife += ("," if pre_rife else "") + "cas=strength=%.2f" % p["cas"]
        post = ""

    dec = subprocess.Popen(
        [core.FFMPEG, "-v", "error"] + hw + ["-i", fixed, "-vf", pre_rife,
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10 ** 8)
    vtmp = os.path.join(workdir, base + "-video.mp4")
    enc_vf = ["-vf", post] if post else []
    enc_w, enc_h = (w, h) if use_sr else (rw, rh)
    encp = subprocess.Popen(
        [core.FFMPEG, "-v", "error", "-f", "rawvideo", "-pix_fmt", pipe,
         "-s", "%dx%d" % (enc_w, enc_h), "-r", str(fps_out), "-i", "-"] + enc_vf
        + enc_args + ["-an", "-y", vtmp],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        bufsize=10 ** 8)

    total = scan["info"]["frames"]

    t_rife = time.time()

    def rife_progress(done, tot, fps):
        if progress:
            pct = 5 + 85.0 * done / max(tot, 1)
            el = time.time() - t_rife
            eta = (el / done) * max(tot - done, 0) if done > 2 else 0
            progress(pct, "Processing: %.0f%% (%.1f fps) | ETA %s"
                     % (pct, fps, _mmss(eta)))
        elif done % 120 == 0:
            log("  RIFE %d/%d (%.0f fps)" % (done, tot, fps))

    if progress:
        progress(3, "menyiapkan model RIFE")

    def write_all(buf):
        """Pipa tanpa buffer bisa menulis sebagian; ulang sampai habis."""
        core._cek_cancel()
        mv = memoryview(buf)
        while len(mv):
            n = encp.stdin.write(mv)
            if not n:
                raise BrokenPipeError("encoder berhenti menerima data")
            mv = mv[n:]

    def read_frame(n):
        """Bungkus baca frame supaya tombol Stop dicek tiap frame."""
        core._cek_cancel()
        return dec.stdout.read(n)

    try:
        st = rife_mod.run(read_frame, write_all, rw, rh, total, bat=6,
                          interp=interp, dropped=dropped, cut_thresh=cut_thresh,
                          progress_callback=rife_progress, pipe=pipe,
                          gen_sharpen=float(p.get("gen_sharpen", 0.0)),
                          streak=streak_obj,
                          sr=None if sr_after else sr_obj,
                          sr_after=sr_obj if sr_after else None,
                          sparkle=sparkle_obj)
    finally:
        try:
            encp.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        if core.CANCEL is not None and core.CANCEL.is_set():
            # hentikan ffmpeg hulu/hilir supaya tidak ada proses yatim
            for pr in (dec, encp):
                try:
                    pr.kill()
                except Exception:  # noqa: BLE001
                    pass
        dec.stdout.close()
        dec.wait()
        encp.wait()

    if encp.returncode != 0:
        raise SystemExit("encode gagal (exit %d)" % encp.returncode)
    if progress:
        progress(92, "menyatukan audio")

    if st.get("infer_fps"):
        log(t("lg_rife_split") % (st["infer_fps"], st.get("gen", st["out"]), st["fps"],
                                  st["device"], " " + st["model"])
            + (" | infer %.1f s / total %.1f s" % (st["infer_sec"], st["sec"])))
    else:
        log(t("lg_rife_done") % (st["in"], st["out"], st["regenerated"],
                                 st["scene_cuts"], st["fps"])
            + " (%s %s)" % (st["device"], st["model"]))
    if st.get("chroma_on"):
        log(t("lg_chroma") % (st.get("chroma_level", 1),
                              st.get("chroma_frac_pct", 0.0),
                              st.get("chroma_frames", 0)))
    log(t("lg_mux"))
    _mux(src, vtmp, out_path)
    if progress:
        progress(100, "selesai")
    dt = time.time() - t0
    log(t("lg_done") % dt)
    return out_path


# ---------------------------------------------------------------------- cli ---
def run_cli():
    ap = argparse.ArgumentParser(description="DVR Magic (RIFE ONNX)")
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("input")
    ap.add_argument("--preset", default="maksimal", choices=list(PRESETS))
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--enc", default="auto", choices=["auto", "gpu", "cpu"],
                    help="auto=encoder GPU terdeteksi, cpu=x264")
    ap.add_argument("--hwdec", default="auto", choices=["auto", "off"])
    ap.add_argument("--pipe", default="auto", choices=["auto", "yuv420p", "rgb24"],
                    help="format frame ke encoder (yuv420p = setengah bandwidth)")
    ap.add_argument("--rife-at", default="auto", choices=["auto", "target", "source"],
                    help="RIFE di resolusi target (U1, tajam) / sumber (U2, ringan) / "
                         "auto: pilih dari biaya terukur (lihat gpu_rife.auto_route)")
    ap.add_argument("--cas-at", default="post", choices=["post", "pre"],
                    help="penajaman cas sesudah RIFE (post) atau sebelum RIFE (pre, "
                         "frame sisipan ikut tajam)")
    ap.add_argument("--repair", action="store_true",
                    help="tambal dropout dengan donor temporal (bukan RIFE)")
    ap.add_argument("--cut", type=float, default=DEFAULT_CUT,
                    help="ambang scene cut (rata-rata selisih 0-1), default 0.12")
    ap.add_argument("--experimental-osd", action="store_true",
                    help="hapus OSD (belum layak, hasil patch kabur)")
    ap.add_argument("--no-sr", action="store_true", help="matikan super-resolution")
    ap.add_argument("--no-streak", action="store_true", help="matikan perbaikan streak")
    ap.add_argument("--lang", choices=["id", "en"], default=None,
                    help="bahasa pesan log (id/en)")
    ap.add_argument("--no-sparkle", action="store_true", help="matikan pembersih butir warna")
    ap.add_argument("--stab", action="store_true",
                    help="nyalakan stabilizer kamera di atas preset yang dipilih")
    a = ap.parse_args()
    if a.lang:
        bahasa.set_bahasa(a.lang)
    if a.no_sr or a.no_streak or a.no_sparkle or a.stab:
        PRESETS[a.preset] = dict(PRESETS[a.preset],
                                 sr=not a.no_sr, streak=not a.no_streak,
                                 sparkle=not a.no_sparkle,
                                 stab=a.stab or bool(PRESETS[a.preset].get("stab")))
    out = a.out or default_output(a.input)
    pipeline(a.input, out, a.preset, print, enc=a.enc, osd_on=a.experimental_osd,
             cut_thresh=a.cut, do_repair=a.repair, hwdec=a.hwdec, pipe=a.pipe,
             rife_at=a.rife_at, cas_at=a.cas_at)


# ------------------------------------------------------------ preview 5 detik ---
def _durasi_klip(src):
    """Durasi dalam detik lewat ffprobe. 0 kalau tidak terbaca."""
    try:
        info = core.probe(src)
        return float(info.get("duration") or 0)
    except Exception:  # noqa: BLE001
        return 0.0


def buat_preview(src, preset, start_s, log=print, lang_mod=None):
    """Render 5 detik dengan preset aktif, lalu hstack ASLI | HASIL. Return path."""
    dur_total = _durasi_klip(src)
    dur_pv = 5.0
    if dur_total and dur_total < dur_pv:
        dur_pv = max(1.0, dur_total - 0.2)
    start_s = max(0.0, min(start_s, max(0.0, (dur_total or dur_pv) - dur_pv)))

    p = PRESETS[preset]
    outdir = os.path.join(tempfile.gettempdir(), "DVRMagic-preview")
    os.makedirs(outdir, exist_ok=True)

    # buang hasil preview lama supaya temp tidak menumpuk
    for f in os.listdir(outdir):
        try:
            os.remove(os.path.join(outdir, f))
        except OSError:
            pass

    potong = os.path.join(outdir, "potongan.mp4")
    akhir = os.path.join(outdir, "preview.mp4")
    workdir = os.path.join(outdir, "_work")
    os.makedirs(workdir, exist_ok=True)

    log(t("pv_working"))
    core.CANCEL = threading.Event()

    # 1. render potongan 5 detik lewat pipeline yang sama dengan render penuh
    potong_src = os.path.join(outdir, "sumber_potong%s" % os.path.splitext(src)[1])
    r = subprocess.run([core.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                        "-ss", "%.3f" % start_s, "-t", "%.3f" % dur_pv, "-i", src,
                        "-c", "copy", potong_src],
                       capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(potong_src):
        raise RuntimeError("gagal memotong klip: " + (r.stderr or "")[-200:])

    pipeline(potong_src, potong, preset, log=lambda *_: None,
             progress=lambda *a, **k: None)

    # 2. hstack: sumber asli (kiri) + hasil (kanan), diberi label tipis
    tinggi = _probe_tinggi(potong)
    if not tinggi:
        tinggi = 720
    fs = max(12, int(tinggi * 0.045))
    vf = (
        "[0:v]scale=-2:{h},drawtext=text='{kl}':x=12:y=12:fontsize={fs}:"
        "fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8[l];"
        "[1:v]scale=-2:{h},drawtext=text='{kn}':x=12:y=12:fontsize={fs}:"
        "fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8[r];"
        "[l][r]hstack=inputs=2[out]"
    ).format(h=int(tinggi), kl=t("pv_label_before"), kn=t("pv_label_after"), fs=fs)

    r2 = subprocess.run([core.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                         "-i", potong_src, "-i", potong,
                         "-filter_complex", vf, "-map", "[out]",
                         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                         "-pix_fmt", "yuv420p", akhir],
                        capture_output=True, text=True)
    if r2.returncode != 0 or not os.path.exists(akhir):
        raise RuntimeError("gagal menyusun preview: " + (r2.stderr or "")[-300:])
    return akhir


def _probe_tinggi(path):
    """Tinggi video, dibaca dari baris 'Stream ... Video:' keluaran ffmpeg -i."""
    try:
        r = subprocess.run([core.FFMPEG, "-hide_banner", "-i", path],
                           capture_output=True, text=True)
        import re as _re
        for baris in (r.stderr or "").splitlines():
            if "Video:" in baris:
                m = _re.search(r"\b(\d{2,5})x(\d{2,5})\b", baris)
                if m:
                    return int(m.group(2))
    except Exception:  # noqa: BLE001
        pass
    return None


# ---------------------------------------------------------------------- gui ---
def _gaya_footer(st):
    """Gaya khusus footer: kecil, tebal, warna terpisah dari teks utama."""
    isi = ("Segoe UI", 9, "bold")
    st.configure("FootHW.TLabel", font=isi, foreground="#7DD3FC", background="#1c1c1c")
    st.configure("FootName.TLabel", font=isi, foreground="#FBBF24", background="#1c1c1c")
    st.configure("FootLink.TLabel", font=isi, foreground="#38BDF8", background="#1c1c1c")


def run_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    try:
        import sv_ttk
    except ImportError:                 # tetap jalan tanpa sv_ttk
        sv_ttk = None

    # tkinterdnd2 memberi jendela yang menerima drop file. Kalau modulnya tidak
    # ada, aplikasi tetap jalan dengan Tk biasa (drag-and-drop saja yang mati).
    try:
        from tkinterdnd2 import TkinterDnD, DND_FILES
        root = TkinterDnD.Tk()
        _ada_dnd = True
    except Exception:                                        # noqa: BLE001
        root = tk.Tk()
        _ada_dnd = False
        DND_FILES = None
    root.geometry("880x660")
    root.minsize(720, 540)
    try:
        root.iconphoto(True, tk.PhotoImage(width=32, height=32))
    except Exception:  # noqa: BLE001
        pass

    BG, FG, MUTED = "#1c1c1c", "#e0e0e0", "#9aa0a6"
    if sv_ttk is not None:
        sv_ttk.set_theme("dark")
    else:
        st0 = ttk.Style()
        st0.theme_use("clam")
        st0.configure(".", background=BG, foreground=FG, fieldbackground="#2a2a2a")
        for nama in ("TFrame", "TLabel", "TLabelframe", "TLabelframe.Label",
                     "TRadiobutton", "TCheckbutton"):
            st0.configure(nama, background=BG, foreground=FG)
        st0.configure("TButton", background="#2f2f2f", foreground=FG)
        st0.configure("TEntry", fieldbackground="#2a2a2a", foreground=FG)

    st = ttk.Style()
    st.configure("Muted.TLabel", foreground=MUTED)
    st.configure("Status.TLabel", foreground=FG)
    st.configure("Warn.TLabel", foreground="#e0a030")
    st.configure("Link.TLabel", foreground="#4da3ff")
    _gaya_footer(st)

    root.configure(bg=BG)
    root.columnconfigure(0, weight=1)
    root.rowconfigure(3, weight=1)

    var_file = tk.StringVar()
    var_preset = tk.StringVar(value=os.environ.get("DVR_PRESET") or "stabil")
    var_status = tk.StringVar()
    var_out = tk.StringVar()
    var_hw = tk.StringVar()
    var_hw2 = tk.StringVar(value="")

    # ------------------------------------------------------------------ input
    inp = ttk.Frame(root, padding=(12, 10, 12, 4))
    inp.grid(row=0, column=0, sticky="ew")
    inp.columnconfigure(1, weight=1)
    lbl_input = ttk.Label(inp)
    lbl_input.grid(row=0, column=0, sticky="w", padx=(0, 8))
    ent = ttk.Entry(inp, textvariable=var_file)
    ent.grid(row=0, column=1, sticky="ew")
    btn_browse = ttk.Button(inp)
    btn_browse.grid(row=0, column=2, sticky="e", padx=(8, 0))
    ttk.Label(inp, textvariable=var_out, style="Muted.TLabel").grid(
        row=1, column=1, columnspan=2, sticky="w", pady=(4, 0))

    # ----------------------------------------------------------------- preset
    box = ttk.LabelFrame(root, padding=(12, 8))
    box.grid(row=1, column=0, sticky="ew", padx=12, pady=(6, 4))
    box.columnconfigure(0, weight=1)
    radios = []
    radio_by_key = {}
    for i, key in enumerate(("stabil", "maksimal", "seimbang", "cepat")):
        rb = ttk.Radiobutton(box, value=key, variable=var_preset)
        rb.grid(row=i, column=0, sticky="w", pady=1)
        radios.append(rb)
        radio_by_key[key] = rb
    var_desc = tk.StringVar()
    ttk.Label(box, textvariable=var_desc, style="Muted.TLabel", justify="left",
              wraplength=780).grid(row=4, column=0, sticky="w", pady=(4, 0))
    var_rife = tk.StringVar()
    lbl_rife = ttk.Label(box, textvariable=var_rife, style="Muted.TLabel",
                         justify="left", wraplength=780)
    lbl_rife.grid(row=5, column=0, sticky="w", pady=(4, 0))
    var_warn = tk.StringVar()
    lbl_warn = ttk.Label(box, textvariable=var_warn, style="Warn.TLabel",
                         wraplength=780, justify="left")
    lbl_warn.grid(row=6, column=0, sticky="w", pady=(6, 0))

    # ----------------------------------------------------------------- action
    act = ttk.Frame(root, padding=(12, 6))
    act.grid(row=2, column=0, sticky="ew")
    act.columnconfigure(3, weight=1)
    btn_run = ttk.Button(act, style="Accent.TButton")
    btn_run.grid(row=0, column=0, sticky="w")
    btn_stop = ttk.Button(act)
    btn_stop.grid(row=0, column=1, sticky="w", padx=(8, 10))
    btn_stop.state(["disabled"])
    btn_prev = ttk.Button(act)
    btn_prev.grid(row=0, column=2, sticky="w", padx=(0, 12))
    btn_prev.state(["disabled"])
    prog = ttk.Progressbar(act, mode="determinate", maximum=100)
    prog.grid(row=0, column=3, sticky="ew")
    ttk.Label(act, textvariable=var_status, style="Status.TLabel",
              width=30, anchor="w").grid(row=0, column=4, sticky="e", padx=(12, 0))

    # baris kedua: posisi klip untuk preview
    pv = ttk.Frame(act)
    pv.grid(row=1, column=0, columnspan=5, sticky="ew", pady=(6, 0))
    pv.columnconfigure(2, weight=1)
    lbl_pv_at = ttk.Label(pv, style="Muted.TLabel")
    lbl_pv_at.grid(row=0, column=0, sticky="w")
    var_pv_time = tk.StringVar()
    ttk.Label(pv, textvariable=var_pv_time, style="Muted.TLabel",
              width=9).grid(row=0, column=1, sticky="w", padx=(6, 10))
    var_pv_pos = tk.DoubleVar(value=50.0)
    scl_pv = ttk.Scale(pv, from_=0, to=100, variable=var_pv_pos,
                       orient="horizontal")
    scl_pv.grid(row=0, column=2, sticky="ew")

    # -------------------------------------------------------------- log panel
    cons = ttk.Frame(root, padding=(12, 4, 12, 4))
    cons.grid(row=3, column=0, sticky="nsew")
    cons.columnconfigure(0, weight=1)
    cons.rowconfigure(0, weight=1)
    logbox = tk.Text(cons, height=14, wrap="none", relief="flat", borderwidth=0,
                     bg="#121212", fg="#E0E0E0", insertbackground="#E0E0E0",
                     selectbackground="#2f4f6f", font=("Consolas", 10),
                     padx=8, pady=6, state="disabled")
    logbox.grid(row=0, column=0, sticky="nsew")
    sb = ttk.Scrollbar(cons, orient="vertical", command=logbox.yview)
    sb.grid(row=0, column=1, sticky="ns")
    logbox.configure(yscrollcommand=sb.set)

    def pasang_warna_log(_event=None):
        logbox.configure(bg="#121212", fg="#E0E0E0", insertbackground="#E0E0E0",
                         selectbackground="#2f4f6f", font=("Consolas", 10))

    logbox.bind("<Map>", pasang_warna_log)
    root.after(400, pasang_warna_log)
    root.after(1500, pasang_warna_log)

    # ----------------------------------------------------------------- footer
    foot = ttk.Frame(root, padding=(12, 4, 12, 10))
    foot.grid(row=4, column=0, sticky="ew")
    foot.columnconfigure(0, weight=1)
    lbl_hw = tk.Label(foot, textvariable=var_hw, justify="left", bg=BG, fg="#7DD3FC",
                     font=("Segoe UI", 9, "bold"))
    lbl_hw.grid(row=0, column=0, sticky="w")
    lbl_hw2 = tk.Label(foot, textvariable=var_hw2, justify="left", bg=BG, fg="#7DD3FC",
                      font=("Segoe UI", 9, "bold"))
    lbl_hw2.grid(row=1, column=0, sticky="w", pady=(1, 0))

    def buka_channel(_event=None):
        if os.environ.get("DVR_LINKTEST"):
            print("LINK_OK " + CHANNEL_URL)
            return
        webbrowser.open(CHANNEL_URL)

    link = tk.Label(foot, text=t("follow_me") + "  @masteguhaja", cursor="hand2", bg=BG,
                     fg="#FBBF24", font=("Segoe UI", 9, "bold"))
    link.grid(row=0, column=1, rowspan=2, sticky="e")
    link.bind("<Button-1>", buka_channel)

    def _buka_qris(qris_path):
        try:
            import donasi
        except Exception:                                    # noqa: BLE001
            log("Donasi: modul QRIS tidak tersedia")
            return
        try:
            payload = open(qris_path, encoding="utf-8").read().strip()
            donasi.donasi_window(root, payload)
        except Exception as e:                               # noqa: BLE001
            log("Donasi: gagal membuka QRIS (%s)" % e)

    def lbl_proyek(parent, pady=(6, 0)):
        """Teks kecil tautan proyek lain. Browser HANYA dibuka saat diklik."""
        lb = ttk.Label(parent, text=t("about_other"), style="Link.TLabel", cursor="hand2")
        lb.pack(anchor="w", pady=pady)
        lb.bind("<Button-1>", lambda _e: webbrowser.open(PROJECT_URL))
        return lb

    def buka_donasi(_event=None):
        if os.environ.get("DVR_LINKTEST"):
            print("LINK_OK donasi=%r paypal=%r" % (DONATE_URL, DONATE_PAYPAL))
            return
        qris = os.path.join(HERE, "qris.txt")
        lokal_link = DONATE_URL
        lokal_qris = (not lokal_link) and os.path.isfile(qris)
        if not lokal_link and not lokal_qris and not DONATE_PAYPAL:
            log("Donasi: belum ada link maupun qris.txt")
            return
        if (lokal_link or lokal_qris) and not DONATE_PAYPAL:
            if lokal_link:
                webbrowser.open(lokal_link)
            else:
                _buka_qris(qris)
            return
        if DONATE_PAYPAL and not (lokal_link or lokal_qris):
            webbrowser.open(DONATE_PAYPAL)
            return

        top = tk.Toplevel(root)
        top.title(t("don_title"))
        top.resizable(False, False)
        frm = ttk.Frame(top, padding=(18, 14))
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text=t("don_title"), font=("Segoe UI", 13, "bold")).pack(anchor="w")
        ttk.Label(frm, style="Muted.TLabel", justify="left", wraplength=440,
                  text=t("don_intro")).pack(anchor="w", pady=(2, 12))
        # --- transfer BCA: khusus bahasa Indonesia ---
        if bahasa.bahasa() == "id" and BCA_NO:
            bca = ttk.Frame(frm)
            bca.pack(fill="x", pady=(0, 10))
            ttk.Label(bca, text=t("don_bca_title"),
                      font=("Segoe UI", 10, "bold")).pack(anchor="w")
            baris_bca = ttk.Frame(bca)
            baris_bca.pack(fill="x", pady=(2, 0))
            ttk.Label(baris_bca, text="Bank BCA  ·  %s" % BCA_NO,
                      font=("Consolas", 11, "bold")).pack(side="left")
            tombol_salin = ttk.Button(baris_bca, text=t("don_bca_copy"))
            tombol_salin.pack(side="right")

            def _salin_nomor():
                try:
                    root.clipboard_clear()
                    root.clipboard_append(BCA_NO)
                    root.update_idletasks()
                    tombol_salin.config(text=t("don_bca_copied"))
                except Exception:                            # noqa: BLE001
                    pass

            tombol_salin.config(command=_salin_nomor)
            ttk.Label(bca, style="Muted.TLabel",
                      text="%s: %s" % (t("don_bca_holder"), BCA_NAME)).pack(anchor="w")
        elif bahasa.bahasa() != "id":
            # slot luar negeri: isi DONATE_INTL (Buy Me a Coffee / Ko-fi) nanti
            if DONATE_INTL:
                ttk.Button(frm, text="Buy Me a Coffee / Ko-fi",
                           command=lambda: (webbrowser.open(DONATE_INTL), top.destroy())
                           ).pack(fill="x", pady=(0, 8))
            elif t("don_intl_note"):
                ttk.Label(frm, style="Muted.TLabel", justify="left", wraplength=440,
                          text=t("don_intl_note")).pack(anchor="w", pady=(0, 8))
        baris = ttk.Frame(frm)
        baris.pack(fill="x")
        if lokal_link:
            ttk.Button(baris, text=t("don_id"),
                       command=lambda: (webbrowser.open(lokal_link), top.destroy())
                       ).pack(fill="x", pady=(0, 6))
        elif lokal_qris:
            ttk.Button(baris, text=t("don_id_qris"),
                       command=lambda: (_buka_qris(qris), top.destroy())
                       ).pack(fill="x", pady=(0, 6))
        if DONATE_PAYPAL:
            ttk.Button(baris, text=t("don_intl"),
                       command=lambda: (webbrowser.open(DONATE_PAYPAL), top.destroy())
                       ).pack(fill="x", pady=(0, 6))
        ttk.Label(frm, style="Muted.TLabel", justify="left", wraplength=440,
                  text=t("don_card")).pack(anchor="w", pady=(4, 8))
        lbl_proyek(frm)
        ttk.Button(frm, text=t("don_later"), command=top.destroy).pack(anchor="e")
        top.transient(root)

    btn_don = tk.Label(foot, cursor="hand2", bg=BG, fg="#38BDF8",
                        font=("Segoe UI", 9, "bold"))
    btn_don.grid(row=2, column=1, sticky="e", pady=(2, 0))
    btn_don.bind("<Button-1>", buka_donasi)

    # ------------------------------------------------------------------ About
    about_win = {"top": None}

    def _tutup_about():
        if about_win["top"] is not None:
            try:
                about_win["top"].destroy()
            except Exception:                                # noqa: BLE001
                pass
            about_win["top"] = None

    def buka_about(_event=None):
        if os.environ.get("DVR_LINKTEST"):
            print("ABOUT_OK")
            return
        _tutup_about()
        top = tk.Toplevel(root)
        about_win["top"] = top
        top.protocol("WM_DELETE_WINDOW", _tutup_about)
        top.title(t("about_title"))
        top.resizable(False, False)
        frm = ttk.Frame(top, padding=(18, 14))
        frm.pack(fill="both", expand=True)

        ttk.Label(frm, text="DVR Magic  v%s" % APP_VERSION,
                  font=("Segoe UI", 14, "bold")).pack(anchor="w")
        ttk.Label(frm, style="Muted.TLabel", justify="left", wraplength=560,
                  text=t("about_tagline")).pack(anchor="w", pady=(2, 10))
        ttk.Label(frm, text=t("about_sub"),
                  font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(4, 4))

        for kunci_mode, kunci_teks in (("cepat", "about_cepat"),
                                       ("seimbang", "about_seimbang"),
                                       ("maksimal", "about_maksimal"),
                                       ("stabil", "about_stabil")):
            blok = ttk.Frame(frm)
            blok.pack(fill="x", anchor="w", pady=(0, 8))
            ttk.Label(blok, text=bahasa.mode(kunci_mode),
                      font=("Segoe UI", 10, "bold")).pack(anchor="w")
            ttk.Label(blok, style="Muted.TLabel", justify="left", wraplength=560,
                      text=t(kunci_teks)).pack(anchor="w")

        ttk.Separator(frm, orient="horizontal").pack(fill="x", pady=(6, 8))
        ttk.Label(frm, style="Muted.TLabel", justify="left", wraplength=560,
                  text=t("about_rife")).pack(anchor="w")
        ttk.Label(frm, style="Muted.TLabel", justify="left", wraplength=560,
                  text="").pack(anchor="w", pady=(6, 0))
        ttk.Label(frm, style="Muted.TLabel", justify="left", wraplength=560,
                  text=t("about_credit")).pack(anchor="w")

        if DONATE_URL or DONATE_PAYPAL:
            don = ttk.Frame(frm)
            don.pack(fill="x", pady=(8, 0))
            ttk.Label(don, text=t("about_support"),
                      style="Muted.TLabel").pack(side="left")
            if DONATE_URL:
                lb = ttk.Label(don, text=t("lk_saweria"), style="Link.TLabel",
                               cursor="hand2")
                lb.pack(side="left", padx=(6, 0))
                lb.bind("<Button-1>", lambda _e: webbrowser.open(DONATE_URL))
            if DONATE_PAYPAL:
                lp = ttk.Label(don, text=t("lk_paypal"), style="Link.TLabel",
                               cursor="hand2")
                lp.pack(side="left", padx=(12, 0))
                lp.bind("<Button-1>", lambda _e: webbrowser.open(DONATE_PAYPAL))

        # --- BCA khusus bahasa Indonesia (EN: pengguna luar negeri tak bisa transfer BCA) ---
        if bahasa.bahasa() == "id" and BCA_NO:
            bca = ttk.Frame(frm)
            bca.pack(fill="x", pady=(8, 0))
            ttk.Label(bca, text="%s — %s — a.n. %s" % (t("don_bca_title"), BCA_NO, BCA_NAME),
                      style="Muted.TLabel").pack(side="left")
            salin2 = ttk.Button(bca, text=t("don_bca_copy"))
            salin2.pack(side="right")
            def _salin2():
                try:
                    root.clipboard_clear()
                    root.clipboard_append(BCA_NO)
                    root.update_idletasks()
                    salin2.config(text=t("don_bca_copied"))
                except Exception:                            # noqa: BLE001
                    pass
            salin2.config(command=_salin2)
        elif bahasa.bahasa() != "id" and DONATE_INTL:
            ttk.Label(frm, style="Muted.TLabel",
                      text="%s: %s" % (t("about_support"), DONATE_INTL)).pack(anchor="w", pady=(8, 0))

        lbl_proyek(frm, pady=(8, 0))
        ttk.Button(frm, text=t("about_close"), command=_tutup_about).pack(
            anchor="e", pady=(10, 0))
        top.transient(root)

    btn_about = tk.Label(foot, cursor="hand2", bg=BG, fg="#38BDF8",
                          font=("Segoe UI", 9, "bold"))
    btn_about.grid(row=3, column=1, sticky="e", pady=(2, 0))
    btn_about.bind("<Button-1>", buka_about)

    # ------------------------------------------------------- terjemahan hidup
    status_now = {"kunci": "st_ready", "pct": None}
    output_now = {"path": ""}

    def _render_status():
        kunci, pct = status_now["kunci"], status_now["pct"]
        if kunci == "st_work" and pct is not None:
            var_status.set(t("st_work") % ("%d" % pct))
        else:
            var_status.set(t(kunci))

    def _render_desc():
        key = var_preset.get()
        var_desc.set(t("d_" + key))
        # catatan RIFE hanya relevan untuk mode yang memakai frame generation
        if key in GPU_PRESETS:
            var_rife.set(t("rife_note"))
            lbl_rife.grid()
        else:
            var_rife.set("")
            lbl_rife.grid_remove()

    # preset berubah -> deskripsi & catatan RIFE ikut menyesuaikan
    var_preset.trace_add("write", lambda *_a: _render_desc())

    def _render_output():
        if output_now["path"]:
            var_out.set(t("output_prefix") + os.path.normpath(output_now["path"]))
        else:
            var_out.set(t("output_empty"))

    btn_lang = tk.Label(foot, cursor="hand2", bg=BG, fg="#38BDF8",
                         font=("Segoe UI", 9, "bold"))
    btn_lang.grid(row=4, column=1, sticky="e", pady=(2, 0))

    btn_cuda = tk.Label(foot, cursor="hand2", bg=BG, fg="#FBBF24",
                        font=("Segoe UI", 9, "bold"))
    btn_cuda.bind("<Button-1>", lambda _e: klik_cuda())
    # grid() dipanggil nanti lewat peringatkan_cuda() hanya kalau CUDA perlu dipasang
    btn_cuda_file = tk.Label(foot, cursor="hand2", bg=BG, fg="#38BDF8",
                             font=("Segoe UI", 9, "bold"))
    btn_cuda_file.bind("<Button-1>", lambda _e: pasang_cuda_pack())

    def _pv_label_waktu(*_a):
        """Tampilkan posisi awal preview sebagai mm:ss."""
        src = var_file.get().strip().strip('"')
        try:
            total = _durasi_klip(src) if src and os.path.exists(src) else 0
        except Exception:  # noqa: BLE001
            total = 0
        if not total:
            var_pv_time.set("--:--")
            return
        mulai = total * (var_pv_pos.get() / 100.0)
        mulai = max(0.0, min(mulai, max(0.0, total - 5.0)))
        var_pv_time.set("%02d:%02d" % (int(mulai) // 60, int(mulai) % 60))

    def _pv_aktif(*_a):
        src = var_file.get().strip().strip('"')
        siap = bool(src) and os.path.exists(src)
        if "disabled" in btn_prev.state():
            if siap:
                btn_prev.state(["!disabled"])
        elif not siap:
            btn_prev.state(["disabled"])
        _pv_label_waktu()

    var_file.trace_add("write", lambda *_a: _pv_aktif())
    var_pv_pos.trace_add("write", lambda *_a: _pv_label_waktu())
    scl_pv.bind("<ButtonRelease-1>", lambda _e: _pv_label_waktu())

    def apply_lang():
        root.title("%s v%s" % (t("judul"), APP_VERSION))
        lbl_input.configure(text=t("input_label"))
        btn_browse.configure(text=t("browse"))
        box.configure(text=t("preset_box"))
        for key, rb in radio_by_key.items():
            rb.configure(text=t("p_" + key))
        btn_run.configure(text=t("start"))
        btn_stop.configure(text=t("stop"))
        btn_prev.configure(text=t("pv_button"))
        lbl_pv_at.configure(text=t("pv_start_at"))
        _pv_label_waktu()
        btn_don.configure(text=t("donate"))
        btn_about.configure(text=t("about"))
        btn_lang.configure(text=t("language"))
        link.configure(text=t("follow_me") + "  @masteguhaja")
        btn_cuda.configure(text=t("cuda_dl_btn"))
        btn_cuda_file.configure(text=t("cuda_file_btn"))
        _render_desc()
        _render_output()
        _render_status()
        if var_warn.get():
            if warn_state["cuda"] is not None:
                var_warn.set(_pesan_cuda(warn_state["cuda"]))
            elif not _cuda_job["jalan"]:
                var_warn.set(t("no_gpu_warn") % (state.get("backend", "?"),
                                                 state.get("enc", "?")))
        if about_win["top"] is not None:          # jendela About ikut bahasa baru
            buka_about()

    def ganti_bahasa(_event=None):
        bahasa.set_bahasa(bahasa.lain())
        apply_lang()

    btn_lang.bind("<Button-1>", ganti_bahasa)

    # sv_ttk memasang style berbasis gambar dan menimpa foreground, jadi warna
    # footer dipaksakan per-widget, bukan hanya lewat ttk.Style.
    def _warnai_footer():
        for w in (lbl_hw, lbl_hw2):
            w.configure(foreground="#7DD3FC", font=("Segoe UI", 9, "bold"))
        link.configure(foreground="#FBBF24", font=("Segoe UI", 9, "bold"))
        for w in (btn_don, btn_about, btn_lang):
            w.configure(foreground="#38BDF8", font=("Segoe UI", 9, "bold"))

    _warnai_footer()
    # sv_ttk memanggil tk_setPalette setelah tema terpasang dan itu menimpa warna
    # widget tk klasik; pasang ulang sesudahnya (pola sama dengan logbox).
    root.bind("<Map>", lambda _e: _warnai_footer(), add="+")
    for _jeda in (300, 900, 1800):
        root.after(_jeda, _warnai_footer)

    # -------------------------------------------------------- antrean UI thread
    q = queue.Queue()

    def drain():
        try:
            while True:
                fn, args = q.get_nowait()
                fn(*args)
        except queue.Empty:
            pass
        root.after(60, drain)

    def ui(fn, *args):
        q.put((fn, args))

    def log(msg):
        _uji = os.environ.get("DVR_UILOG")
        if _uji:
            try:
                with open(_uji, "a", encoding="utf-8") as f:
                    f.write(str(msg) + "\n")
            except OSError:
                pass

        def _do():
            logbox.configure(state="normal")
            logbox.insert("end", str(msg) + "\n")
            logbox.see("end")
            logbox.configure(state="disabled")
        ui(_do)

    def set_progress(pct, _text=None):
        def _do():
            prog["value"] = max(0, min(100, pct))
            status_now["kunci"] = "st_work"
            status_now["pct"] = pct
            _render_status()
        ui(_do)

    def pick():
        f = filedialog.askopenfilename(
            title=t("pick_title"),
            filetypes=[(t("pick_filter"), "*.avi *.mp4 *.mov *.mkv *.ts"),
                       (t("pick_all"), "*.*")])
        if f:
            var_file.set(f)
            output_now["path"] = default_output(f)
            _render_output()

    btn_browse.configure(command=pick)

    def _terima_drop(event):
        """Terima satu atau beberapa file yang dijatuhkan ke jendela."""
        try:
            berkas = root.tk.splitlist(event.data)
        except Exception:                                    # noqa: BLE001
            berkas = [event.data]
        video = [b for b in berkas
                 if os.path.splitext(b)[1].lower() in
                 (".avi", ".mp4", ".mov", ".mkv", ".ts", ".m2ts")]
        if not video:
            return
        var_file.set(os.path.normpath(video[0]))
        output_now["path"] = default_output(video[0])
        _render_output()
        if len(video) > 1:
            log("%s: %d" % (t("drop_more"), len(video) - 1))

    if _ada_dnd:
        for _w in (root, logbox):
            try:
                _w.drop_target_register(DND_FILES)
                _w.dnd_bind("<<Drop>>", _terima_drop)
            except Exception:                                # noqa: BLE001
                pass

    state = {"gpu": True, "backend": "?", "enc": "?"}

    def set_busy(busy):
        def _do():
            for w in [btn_browse, ent]:
                w.state(["disabled"] if busy else ["!disabled"])
            for k, rb in radio_by_key.items():
                if busy or (k in GPU_PRESETS and not state["gpu"]):
                    rb.state(["disabled"])
                else:
                    rb.state(["!disabled"])
            btn_run.state(["disabled"] if busy else ["!disabled"])
            btn_stop.state(["!disabled"] if busy else ["disabled"])
            if busy:
                btn_prev.state(["disabled"])
            else:
                _pv_aktif()
        ui(_do)

    def terapkan_gpu(ada_gpu, backend="CPU", enc="libx264"):
        state["gpu"] = bool(ada_gpu)
        state["backend"] = backend
        state["enc"] = enc
        if ada_gpu:
            var_warn.set("")
        else:
            var_warn.set(t("no_gpu_warn") % (backend, enc))
            if var_preset.get() in GPU_PRESETS:
                var_preset.set("seimbang")
        set_busy(False)

    def finish(ok, payload):
        _uji = bool(os.environ.get("DVR_AUTOSTART"))
        prog["value"] = 100 if ok else 0
        if ok:
            status_now["kunci"], status_now["pct"] = "st_done", None
            _render_status()
            log(t("log_result") + os.path.normpath(payload))
            if not _uji:
                messagebox.showinfo(t("done_title"), t("done_msg") + payload)
                try:
                    os.startfile(os.path.dirname(payload))  # noqa: S606
                except Exception:  # noqa: BLE001
                    pass
        elif payload == "cancel":
            status_now["kunci"], status_now["pct"] = "st_cancel", None
            _render_status()
            log(t("log_stopped"))
        else:
            status_now["kunci"], status_now["pct"] = "st_fail", None
            _render_status()
            log(t("log_failed") + str(payload))
            if not _uji:
                messagebox.showerror(t("fail_title"), str(payload)[:800])
        core.CANCEL = None
        set_busy(False)
        if _uji:
            log("STATUS_AKHIR " + var_status.get())
            root.after(600, root.destroy)

    def worker(src, out, preset):
        try:
            core.CANCEL = threading.Event()
            pip_e = pipeline(src, out, preset, log=log, progress=set_progress)
            ui(finish, True, out)
            return pip_e
        except core.Dibatalkan:
            _bersihkan(out)
            ui(finish, False, "cancel")
        except Exception as e:  # noqa: BLE001
            _bersihkan(out)
            ui(finish, False, e)

    def _bersihkan(out):
        for p in (out, os.path.join(os.path.dirname(os.path.abspath(out)), "_work",
                                    os.path.splitext(os.path.basename(out))[0] + "-video.mp4")):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass

    def start():
        src = var_file.get().strip().strip('"')
        if not src or not os.path.exists(src):
            messagebox.showwarning(t("warn_input_t"), t("warn_input_m"))
            return
        if var_preset.get() in GPU_PRESETS and not state["gpu"]:
            messagebox.showwarning(t("warn_gpu_t"), t("warn_gpu_m"))
            return
        out = default_output(src)
        output_now["path"] = out
        _render_output()
        log("—" * 60)
        log(t("log_input") + os.path.normpath(src))
        log(t("log_output") + os.path.normpath(out))
        log(t("log_mode") + bahasa.mode(var_preset.get()))
        log(t("log_scan"))
        set_busy(True)
        set_progress(0)
        threading.Thread(target=worker, args=(src, out, var_preset.get()),
                         daemon=True).start()

    def stop():
        if core.CANCEL is not None:
            core.CANCEL.set()
            status_now["kunci"], status_now["pct"] = "st_stopping", None
            _render_status()
            log(t("log_stopping"))

    btn_run.configure(command=start)
    btn_stop.configure(command=stop)

    # --- indikator sibuk saat preview: jam pasir + titik berjalan + progress bar ---
    _pv_sibuk = {"aktif": False, "fase": 0, "job": None}

    def _pv_tick():
        if not _pv_sibuk["aktif"]:
            return
        _pv_sibuk["fase"] = (_pv_sibuk["fase"] % 3) + 1
        var_status.set(t("pv_working_busy") + "." * _pv_sibuk["fase"])
        _pv_sibuk["job"] = root.after(350, _pv_tick)

    def _pv_sibuk_mulai():
        _pv_sibuk["aktif"] = True
        _pv_sibuk["fase"] = 0
        status_now["kunci"], status_now["pct"] = "pv_working", None
        _render_status()
        try:
            root.configure(cursor="watch")
            prog.configure(mode="indeterminate")
            prog.start(15)
        except Exception:                                  # noqa: BLE001
            pass
        btn_prev.state(["disabled"])
        _pv_tick()

    def _pv_sibuk_henti():
        _pv_sibuk["aktif"] = False
        if _pv_sibuk["job"] is not None:
            try:
                root.after_cancel(_pv_sibuk["job"])
            except Exception:                              # noqa: BLE001
                pass
            _pv_sibuk["job"] = None
        try:
            prog.stop()
            prog.configure(mode="determinate")
            prog["value"] = 0
            root.configure(cursor="")
        except Exception:                                  # noqa: BLE001
            pass
        status_now["kunci"], status_now["pct"] = "st_ready", None
        _render_status()
        _pv_aktif()

    def buka_preview():
        src = var_file.get().strip().strip('"')
        if not src or not os.path.exists(src):
            messagebox.showwarning(t("warn_input_t"), t("pv_need_file"))
            return
        if var_preset.get() in GPU_PRESETS and not state["gpu"]:
            messagebox.showwarning(t("warn_gpu_t"), t("warn_gpu_m"))
            return
        total = _durasi_klip(src)
        if total and total < 1.5:
            messagebox.showwarning(t("pv_failed"), t("pv_too_short"))
            return
        mulai = total * (var_pv_pos.get() / 100.0) if total else 0.0

        def kerja():
            """Thread pekerja: HANYA render. Semua sentuh UI lewat ui()."""
            try:
                path = buat_preview(src, var_preset.get(), mulai, log=log)
            except Exception as exc:  # noqa: BLE001
                pesan = str(exc)[:400]          # ikat dulu: `exc` mati di akhir except

                def _gagal(msg=pesan):
                    _pv_sibuk_henti()
                    messagebox.showerror(t("pv_failed"), msg)
                ui(_gagal)
                return

            def _selesai():
                _pv_sibuk_henti()
                log(t("pv_ready"))
                if os.environ.get("DVR_UILOG"):
                    log("PREVIEW_PATH " + path)
                else:
                    try:
                        os.startfile(path)      # noqa: S606
                    except Exception as e:  # noqa: BLE001
                        log("%s: %s" % (t("pv_failed"), e))
            ui(_selesai)

        _pv_sibuk_mulai()
        threading.Thread(target=kerja, daemon=True).start()

    btn_prev.configure(command=buka_preview)

    def perbarui_status_cuda(st):
        """CUDA aktif: cukup catat di footer, tidak perlu dialog."""
        warn_state["cuda"] = None
        var_warn.set("")
        log("%s · %s" % (t("cuda_status_ok"), st.get("nama_gpu") or "NVIDIA"))

    def perbarui_status_dml(st):
        """DirectML aktif (AMD/Intel): GPU dipakai lewat DirectX, tanpa dialog."""
        var_warn.set(t("dml_status_ok"))
        log("%s · %s" % (t("dml_status_ok"), st.get("nama_gpu") or "GPU"))

    def _pesan_cuda(st):
        nama = st.get("nama_gpu") or "?"
        if st.get("ada_gpu_nvidia") and (st.get("dll_hilang") or []):
            return t("cuda_warn_missing") % nama
        if st.get("ada_gpu_nvidia"):
            return t("cuda_warn_failed") % (nama, (st.get("pesan") or "")[:200])
        return t("cuda_warn_nogpu") % nama

    def peringatkan_cuda(st):
        """CUDA tidak aktif. Tampilkan alasan SEBENARNYA, bukan diam-diam CPU."""
        ada = st.get("ada_gpu_nvidia")
        warn_state["cuda"] = st
        pesan = _pesan_cuda(st)
        var_warn.set(pesan)
        log("%s: %s" % (t("cuda_warn_t"), pesan.replace("\n", " ")))
        if ada:
            try:
                _cuda_tombol_ok()
                btn_cuda.grid(row=5, column=1, sticky="e", pady=(2, 0))
                btn_cuda_file.grid(row=6, column=1, sticky="e", pady=(1, 0))
            except Exception:                                # noqa: BLE001
                pass
            messagebox.showwarning(t("cuda_warn_t"), pesan)

    _cuda_job = {"jalan": False, "batal": None}
    warn_state = {"cuda": None}      # status terakhir dari peringatkan_cuda()

    def _cuda_tombol_ok():
        try:
            btn_cuda.configure(text=t("cuda_dl_btn"), fg="#FBBF24")
        except Exception:                                    # noqa: BLE001
            pass

    def pasang_cuda_pack():
        """Pasang CUDA Pack dari file .zip yang sudah diunduh manual."""
        if cuda_pack is None:
            return
        f = filedialog.askopenfilename(
            title=t("cuda_install_title"),
            filetypes=[(t("cuda_zip_filter"), "*.zip"), (t("pick_all"), "*.*")])
        if not f:
            return
        ok, info = cuda_pack.pasang_pack(f)
        if ok:
            messagebox.showinfo(t("cuda_install_ok").split("\n")[0],
                                t("cuda_install_ok") % info)
            log("%s: %s" % (t("cuda_install_ok").split("\n")[0], info))
        else:
            messagebox.showerror(t("cuda_install_fail"), str(info)[:400])

    def _cuda_progres(sudah, total):
        """Callback dari thread unduhan: teks progres di label peringatan."""
        mb = sudah / 1048576.0
        if total:
            teks = t("cuda_dl_progress") % (int(sudah * 100 // total),
                                            "%.0f" % mb,
                                            "%.0f" % (total / 1048576.0))
        else:
            teks = t("cuda_dl_bytes") % ("%.0f" % mb)
        ui(var_warn.set, teks)

    def _cuda_selesai(ok, info):
        _cuda_job["jalan"] = False
        _cuda_job["batal"] = None
        _cuda_tombol_ok()
        teks = str(info)
        judul = t("cuda_install_ok").split("\n")[0]
        if os.environ.get("DVR_UILOG"):
            log(("CUDA_PACK_OK " if ok else "CUDA_PACK_FAIL ") + teks)
        if ok:
            warn_state["cuda"] = None
            var_warn.set("")
            log("%s %s" % (judul, teks))
            messagebox.showinfo(judul, t("cuda_install_ok") % teks)
        elif teks.strip() == "dibatalkan":
            var_warn.set(t("cuda_dl_batal"))
            log(t("cuda_dl_batal"))
        else:
            var_warn.set(t("cuda_dl_fail_warn"))
            log("%s: %s" % (t("cuda_install_fail"), teks))
            messagebox.showerror(t("cuda_install_fail"), teks[:400])

    def unduh_cuda_pack():
        """Tombol kuning: unduh CUDA Pack dari GitHub (progres) lalu pasang."""
        if cuda_pack is None or _cuda_job["jalan"]:
            return
        _cuda_job["jalan"] = True
        batal = threading.Event()
        _cuda_job["batal"] = batal
        try:
            btn_cuda.configure(text=t("cuda_dl_btn_run"), fg="#7DD3FC")
        except Exception:                                    # noqa: BLE001
            pass
        var_warn.set(t("cuda_dl_mulai"))
        log(t("cuda_dl_mulai"))

        def kerja():
            try:
                ok, info = cuda_pack.unduh_dan_pasang(progres=_cuda_progres, batal=batal)
            except Exception as e:                           # noqa: BLE001
                ok, info = False, str(e)[:300]
            ui(_cuda_selesai, ok, info)

        threading.Thread(target=kerja, daemon=True).start()

    def klik_cuda():
        """Klik tombol kuning: mulai unduh, atau batalkan kalau sedang jalan."""
        if _cuda_job["jalan"]:
            ev = _cuda_job["batal"]
            if ev is not None:
                ev.set()
            return
        unduh_cuda_pack()

    def detect():
        try:
            caps, label = hardware()
            backend = backend_honest()
            enc = caps.get("best", {}).get("encoder", "libx264")
            # RIFE tetap boleh jalan lewat CPU; jangan kunci mode Ultra cuma karena
            # CUDA belum aktif — dulu 1.1.5 juga membolehkan. Yang penting labelnya jujur.
            ada_gpu = bool(caps.get("gpu"))
            if os.environ.get("DVR_FORCE_NOGPU"):
                ada_gpu = False
            cr = cpu_ram_label()
            # label selalu sebut GPU yang benar-benar ada (Intel UHD pun ditulis),
            # dan backend-nya jujur: CUDA hanya kalau aktif.
            ui(var_hw.set, label)
            ui(var_hw2.set, cr)
            ui(terapkan_gpu, ada_gpu, backend, enc)

            # ---- verifikasi CUDA nyata: jangan percaya provider terdaftar saja
            if cuda_pack is None:
                return
            st = status_gpu_cached()
            if st.get("cuda_aktif"):
                ui(perbarui_status_cuda, st)
                return
            # backend DirectML (AMD/Intel): GPU tetap dipakai, tidak perlu dialog
            if backend == "DirectML":
                ui(perbarui_status_dml, st)
                return
            # tidak aktif -> tampilkan alasan jujur, jangan diam
            ui(peringatkan_cuda, st)
        except Exception as e:  # noqa: BLE001
            ui(var_hw.set, "%s: %s" % (t("gpu_none"), str(e)[:60]))
            ui(terapkan_gpu, False, "unknown", "unknown")

    # teks awal
    apply_lang()

    def _bersih_preview(*_a):
        d = os.path.join(tempfile.gettempdir(), "DVRMagic-preview")
        if os.path.isdir(d):
            for f in os.listdir(d):
                try:
                    os.remove(os.path.join(d, f))
                except OSError:
                    pass

    root.protocol("WM_DELETE_WINDOW",
                  lambda: (_bersih_preview(), root.destroy()))

    root.after(60, drain)
    threading.Thread(target=detect, daemon=True).start()

    if os.environ.get("DVR_AUTOCUDA"):     # kait uji: langsung unduh CUDA Pack
        root.after(3000, unduh_cuda_pack)
    if os.environ.get("DVR_OPEN_ABOUT"):    # kait uji/screenshot
        root.after(2500, buka_about)
    if os.environ.get("DVR_AUTOPREVIEW"):   # kait uji/screenshot preview
        root.after(2500, buka_preview)

    _prefill = os.environ.get("DVR_PREFILL")
    if _prefill:
        var_file.set(_prefill)
        output_now["path"] = default_output(_prefill)
        _render_output()
        if os.environ.get("DVR_AUTOSTART"):
            root.after(1500, start)

    if os.environ.get("DVR_SELFTEST"):
        def _lapor(tahap):
            def _walk(w):
                for c in w.winfo_children():
                    yield c
                    yield from _walk(c)
            pilihan = [c.cget("text") for c in _walk(root)
                       if c.winfo_class() == "TRadiobutton"]
            tombol = [c.cget("text") for c in _walk(root)
                      if c.winfo_class() == "TButton"]
            print("GUI_%s judul=%r ukuran=%s mode=%s tombol=%s"
                  % (tahap, root.title(), root.geometry().split("+")[0],
                     " | ".join(pilihan), " | ".join(tombol)))
            print("GUI_%s status=%r run=%s stop=%s browse=%s"
                  % (tahap, var_status.get(), btn_run.state(), btn_stop.state(),
                     btn_browse.state()))
            print("GUI_%s preset=%r desc=%r rife_visible=%s"
                  % (tahap, var_preset.get(), var_desc.get(), lbl_rife.winfo_ismapped()))
            print("GUI_%s footer=%r/%r/%r hw=%r"
                  % (tahap, link.cget("text"), btn_don.cget("text"),
                     btn_about.cget("text"), var_hw.get()))
            if tahap == "AWAL" and not os.environ.get("DVR_AUTOSTART"):
                root.destroy()

        root.after(2000, _lapor, "AWAL")
        if os.environ.get("DVR_AUTOSTART"):
            root.after(6000, _lapor, "SAAT_RENDER")
    root.mainloop()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        sys.argv.pop(1)
        run_cli()
    elif len(sys.argv) > 1:
        run_cli()
    else:
        run_gui()
