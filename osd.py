"""osd.py — deteksi dan hapus OSD (teks/ikon yang menempel di layar) pada rekaman FPV.

Cara kerja:
 1. Sampel ratusan frame. Piksel OSD selalu berupa tepi tajam di frame yang sama
    sepanjang klip, sementara tepi pemandangan bergerak. Jadi yang dicari:
    piksel yang "bertepi" di hampir semua frame, dengan kecerahan yang stabil.
 2. Komponen yang terlalu luas dibuang (itu pemandangan diam, bukan OSD).
 3. Tiap frame, area mask diisi dari piksel sekelilingnya (difusi), jadi teks
    hilang dan latar di belakangnya disambung.

Tanpa OpenCV, tanpa scipy: cukup numpy. Jalan di CT108 maupun PC Windows.
"""
import json
import os
import subprocess
import sys

import numpy as np

FFMPEG = os.environ.get("DVR_FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("DVR_FFPROBE", "ffprobe")


# ---------------------------------------------------------------- util gambar

def _gray(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def _grad(g):
    """Magnitudo gradien Sobel sederhana, dipadatkan ke atas."""
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    return np.abs(gx) + np.abs(gy)


def _label(mask):
    """Connected components 4-tetangga, dua lintasan. Kembalikan label + jumlah."""
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    parent = [0]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    nxt = 1
    for y in range(h):
        row = mask[y]
        lrow = lab[y]
        for x in range(w):
            if not row[x]:
                continue
            up = lrow[x] if y else 0
            left = lrow[x - 1] if x else 0
            if up and left:
                union(up, left)
                lrow[x] = min(up, left)
            elif up:
                lrow[x] = up
            elif left:
                lrow[x] = left
            else:
                parent.append(nxt)
                lrow[x] = nxt
                nxt += 1
    # rapatkan nomor
    remap = {}
    out = np.zeros((h, w), np.int32)
    k = 0
    hh = lab.tolist()
    for y in range(h):
        for x in range(w):
            v = hh[y][x]
            if v:
                r = find(v)
                if r not in remap:
                    k += 1
                    remap[r] = k
                out[y, x] = remap[r]
    return out, k


def _dilate(mask, r=2):
    m = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            m |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return m


def _fill_holes(m):
    """Isi lubang tertutup pada mask (pakai banjir dari tepi gambar)."""
    h, w = m.shape
    outside = np.zeros((h, w), bool)
    outside[0, :] = ~m[0, :]
    outside[-1, :] = ~m[-1, :]
    outside[:, 0] = ~m[:, 0]
    outside[:, -1] = ~m[:, -1]
    while True:
        nxt = outside.copy()
        nxt[1:, :] |= outside[:-1, :]
        nxt[:-1, :] |= outside[1:, :]
        nxt[:, 1:] |= outside[:, :-1]
        nxt[:, :-1] |= outside[:, 1:]
        nxt &= ~m
        if np.array_equal(nxt, outside):
            break
        outside = nxt
    return m | ~outside


def _boxes(mask, pad=6, cell=24):
    """Pecah mask jadi kotak-kotak kecil supaya inpaint murah."""
    h, w = mask.shape
    out = []
    for y0 in range(0, h, cell):
        for x0 in range(0, w, cell):
            blk = mask[y0:y0 + cell, x0:x0 + cell]
            if blk.any():
                out.append((max(0, y0 - pad), min(h, y0 + cell + pad),
                            max(0, x0 - pad), min(w, x0 + cell + pad)))
    return out


# ------------------------------------------------------------------ pembacaan

def _probe(path):
    p = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height,r_frame_rate",
                        "-of", "json", path], capture_output=True, text=True)
    s = json.loads(p.stdout)["streams"][0]
    num, den = (s.get("r_frame_rate") or "30/1").split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den or 1)


def _nframes(path, fps):
    p = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=nb_frames,duration", "-of", "json", path],
                       capture_output=True, text=True)
    s = json.loads(p.stdout)["streams"][0]
    try:
        return int(s["nb_frames"])
    except Exception:
        return max(1, int(float(s.get("duration") or 0) * fps))


def _frames(path, w, h, step=1, limit=None, pix="rgb24"):
    """Iterator frame RGB penuh (native resolusi)."""
    cmd = [FFMPEG, "-v", "error", "-i", path]
    if step > 1:
        cmd += ["-vf", f"select=not(mod(n\\,{step})),setpts=N/FRAME_RATE/TB"]
    cmd += ["-f", "rawvideo", "-pix_fmt", pix, "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         bufsize=10 ** 8)
    size = w * h * 3
    n = 0
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            n += 1
            if limit and n >= limit:
                break
    finally:
        p.stdout.close()
        p.kill()


# -------------------------------------------------------------------- deteksi

def detect(path, samples=180, edge_frac=0.85, area_max=0.02, verbose=False, osd_bright=False):
    """Kembalikan (mask bool HxW, info dict)."""
    w, h, fps = _probe(path)
    nframes = _nframes(path, fps)
    step = max(1, nframes // max(1, samples))
    edge = np.zeros((h, w), np.float32)
    mean = np.zeros((h, w), np.float64)
    sq = np.zeros((h, w), np.float64)
    sat = np.zeros((h, w), np.float32)
    n = 0
    for f in _frames(path, w, h, step=step, limit=samples):
        g = _gray(f.astype(np.float32))
        edge += (_grad(g) > 28).astype(np.float32)
        mean += g
        sq += g * g
        sat += (f.max(axis=2).astype(np.float32) - f.min(axis=2).astype(np.float32))
        n += 1
    if n == 0:
        raise RuntimeError("tidak ada frame terbaca")
    edge /= n
    mean /= n
    var = np.maximum(sq / n - mean * mean, 0)
    std = np.sqrt(var)
    sat /= n

    # OSD: tepi yang menetap di tempat yang sama sepanjang klip. Pemandangan
    # bergerak, jadi tepinya tidak pernah menetap; teks OSD selalu menetap.
    cand = edge > edge_frac
    if osd_bright:
        cand &= (mean > 150) | (mean < 75)

    # bersihkan: buang komponen raksasa (pemandangan diam) dan bintik 1-2 px
    # buang kerumunan bintik terpisah: OSD selalu berkelompok
    cell = 32
    dens = np.zeros((h // cell + 1, w // cell + 1), np.int32)
    for (yy, xx) in zip(*np.nonzero(cand)):
        dens[yy // cell, xx // cell] += 1
    ok = np.zeros_like(dens, bool)
    ok[1:-1, 1:-1] = dens[1:-1, 1:-1] >= 8
    # tumbuhkan satu sel ke segala arah supaya pinggiran huruf tidak terpotong
    grow = ok.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            grow |= np.roll(np.roll(ok, dy, 0), dx, 1)
    blocky = np.repeat(np.repeat(grow, cell, 0), cell, 1)[:h, :w]
    cand &= blocky

    lab, k = _label(cand)
    keep = np.zeros((h, w), bool)
    sizes = {}
    ys, xs = np.nonzero(lab)
    for y, x in zip(ys.tolist(), xs.tolist()):
        sizes[lab[y, x]] = sizes.get(lab[y, x], 0) + 1
    lim = area_max * h * w
    for i, s in sizes.items():
        if 3 <= s <= lim:
            keep |= lab == i
    # lubang di dalam huruf (badan putih, bukan tepinya) ikut diisi
    keep = _fill_holes(keep)
    mask = _dilate(keep, 4)

    info = {"width": w, "height": h, "fps": round(fps, 3), "frames": n,
            "coverage": round(float(mask.mean()) * 100, 3),
            "components": k, "source": os.path.basename(path)}
    if verbose:
        print(json.dumps(info, indent=2))
    return mask, info


# ------------------------------------------------------------------- inpaint

def _down(a, w):
    """Setengah ukuran: rata-rata 2x2 berbobot."""
    hh, ww = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    a = a[:hh, :ww]
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) * 0.25


def _up(a, shape):
    """Dua kali ukuran, bilinear (nearest + rata-rata tetangga)."""
    rep = np.repeat(np.repeat(a, 2, 0), 2, 1)
    p = np.pad(rep, ((1, 1), (1, 1)) + ((0, 0),) * (rep.ndim - 2), mode="edge")
    sm = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) * 0.25
    out = rep * 0.55 + sm * 0.45
    oh, ow = shape[:2]
    out = out[:oh, :ow]
    if out.shape[0] < oh or out.shape[1] < ow:
        pad = ((0, max(0, oh - out.shape[0])), (0, max(0, ow - out.shape[1])))
        out = np.pad(out, pad + ((0, 0),) * (out.ndim - 2), mode="edge")
    return out


def _pyramid_fill(img, m):
    """Isi area mask dengan latar yang diperkirakan dari sekelilingnya (piramida).

    Jauh lebih cepat daripada iterasi difusi per piksel, dan untuk tulisan OSD
    yang tipis hasilnya tidak bisa dibedakan dari latar aslinya.
    """
    known = (~m).astype(np.float32)          # (H,W)
    val = img * known[..., None]
    levels = [(val.copy(), known.copy())]
    while min(val.shape[0], val.shape[1]) > 12:
        val = _down(val, None)
        known = _down(known, None)
        levels.append((val, known.copy()))
    # dari lapisan terkecil ke atas: isi bagian kosong dengan lapisan di bawahnya
    val, known = levels[-1]
    filled = val / np.maximum(known[..., None], 1e-6)
    for val, known in reversed(levels[:-1]):
        up = _up(filled, val.shape)
        cur = val / np.maximum(known[..., None], 1e-6)
        alpha = np.clip(known[..., None], 0, 1)
        filled = cur * alpha + up * (1 - alpha)
    return filled


def save_png(gray, path):
    """Tulis PNG grayscale tanpa dependensi (numpy + zlib saja)."""
    import struct, zlib
    a = np.asarray(gray, np.uint8)
    h, w = a.shape
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)
    return path


def preview_mask(img, mask, path):
    """PNG: frame asli dengan area OSD ditandai merah (untuk dicek manusia)."""
    out = img.astype(np.float32).copy()
    m = mask
    out[m] = out[m] * 0.25 + np.array([255, 40, 40], np.float32) * 0.75
    rgb = np.clip(out, 0, 255).astype(np.uint8)
    gray = (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114)
    save_png(gray.astype(np.uint8), path)
    return path

def _shift(img, dy, dx):
    """Geser gambar bulat; area yang keluar tepi diisi edge."""
    out = np.roll(np.roll(img, dy, 0), dx, 1)
    if dy > 0:
        out[:dy] = out[dy:dy + 1]
    elif dy < 0:
        out[dy:] = out[dy - 1:dy]
    if dx > 0:
        out[:, :dx] = out[:, dx:dx + 1]
    elif dx < 0:
        out[:, dx:] = out[:, dx - 1:dx]
    return out


def _global_shift(gray_prev, gray_cur, rng=14, scale=4):
    """Perkiraan geseran global antara dua frame (pencarian kasar + halus)."""
    a = gray_prev[::scale, ::scale]
    b = gray_cur[::scale, ::scale]
    best, bdy, bdx = None, 0, 0
    for dy in range(-rng, rng + 1, 2):
        for dx in range(-rng, rng + 1, 2):
            sa = _shift(a, dy, dx)
            d = float(np.abs(sa - b).mean())
            if best is None or d < best:
                best, bdy, bdx = d, dy, dx
    for dy in range(bdy - 1, bdy + 2):
        for dx in range(bdx - 1, bdx + 2):
            sa = _shift(a, dy, dx)
            d = float(np.abs(sa - b).mean())
            if d < best:
                best, bdy, bdx = d, dy, dx
    return bdy, bdx, best


def inpaint(img, mask, feather=1):
    """img uint8 HxWx3, mask bool. Kembalikan uint8 bersih."""
    if not mask.any():
        return img
    src = img.astype(np.float32)
    filled = _pyramid_fill(src, mask)
    a = mask.astype(np.float32)[..., None]
    if feather:
        p = np.pad(a, ((feather, feather), (feather, feather), (0, 0)), mode="edge")
        a = (p[:-2 * feather, 1:-1] + p[2 * feather:, 1:-1] +
             p[1:-1, :-2] + p[1:-1, 2 * feather:]) * 0.25
        a = np.maximum(a, mask.astype(np.float32)[..., None])
    out = src * (1 - a) + filled * a
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def inpaint_temporal(img, mask, donors):
    """Isi mask dari frame lain yang isinya bergeser (donor), sisanya piramida.

    Teks OSD diam di tempat, pemandangan bergerak. Jadi piksel yang tertutup teks
    di frame ini sering sudah terlihat di frame sebelumnya. Itu tekstur asli, bukan
    gambar rata hasil dugaan.
    """
    if not mask.any():
        return img
    out = img.astype(np.float32).copy()
    m = mask.copy()
    for donor, dy, dx in donors:          # terdekat dulu
        if not m.any():
            break
        moved = _shift(donor, dy, dx).astype(np.float32)
        valid = m & ~_shift(mask, dy, dx)
        if valid.any():
            out[valid] = moved[valid]
            m &= ~valid
    if m.any():
        filled = _pyramid_fill(out, m)
        out[m] = filled[m]
    a = mask.astype(np.float32)[..., None]
    return np.clip(img.astype(np.float32) * (1 - a) + out * a + 0.5, 0, 255).astype(np.uint8)



def _clusters(mask, cell=48, min_px=6):
    """Kelompokkan area mask jadi beberapa kotak (OSD biasanya di pojok/tengah)."""
    h, w = mask.shape
    gh, gw = h // cell + 1, w // cell + 1
    dens = np.zeros((gh, gw), np.int32)
    ys, xs = np.nonzero(mask)
    np.add.at(dens, (ys // cell, xs // cell), 1)
    on = dens >= min_px
    seen = np.zeros_like(on, bool)
    boxes = []
    for i in range(gh):
        for j in range(gw):
            if not on[i, j] or seen[i, j]:
                continue
            stack, i0, i1, j0, j1 = [(i, j)], i, i, j, j
            seen[i, j] = True
            while stack:
                ci, cj = stack.pop()
                i0, i1, j0, j1 = min(i0, ci), max(i1, ci), min(j0, cj), max(j1, cj)
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        ni, nj = ci + di, cj + dj
                        if 0 <= ni < gh and 0 <= nj < gw and on[ni, nj] and not seen[ni, nj]:
                            seen[ni, nj] = True
                            stack.append((ni, nj))
            pad = 16
            boxes.append((max(0, i0 * cell - pad), min(h, (i1 + 1) * cell + pad),
                          max(0, j0 * cell - pad), min(w, (j1 + 1) * cell + pad)))
    return boxes


def _phase(a, b):
    """Geseran lokal a->b lewat phase correlation dengan jendela Hann."""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fa = np.fft.rfft2((a - a.mean()) * win)
    fb = np.fft.rfft2((b - b.mean()) * win)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9
    c = np.fft.irfft2(r, s=a.shape)
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    dy = iy if iy <= h // 2 else iy - h
    dx = ix if ix <= w // 2 else ix - w
    return dy, dx, float(c.max())



def inpaint_offsets(img, mask, offsets=((-16, 0), (16, 0), (0, -16), (0, 16),
                                       (-12, -12), (12, 12), (-12, 12), (12, -12),
                                       (-24, 0), (24, 0), (0, -24), (0, 24)),
                   feather=1):
    """Isi mask dengan piksel asli dari sekitarnya (beberapa geseran, ambil median).

    Median dari beberapa arah menjaga tekstur tetap tekstur (bukan rata seperti
    difusi), dan sekaligus menekan noise. Kalau semua arah kena mask juga,
    bagian itu jatuh ke isian piramida.
    """
    if not mask.any():
        return img
    src = img.astype(np.float32)
    ys, xs = np.nonzero(mask)
    samples = []
    m8 = mask.view(np.uint8)
    for dy, dx in offsets:
        sh = _shift(src, dy, dx)
        sm = _shift(m8, dy, dx)
        v = sh[ys, xs]
        ok = sm[ys, xs] == 0
        v[~ok] = np.nan
        samples.append(v)
    stack = np.stack(samples, 0)                       # (K, N, 3)
    with np.errstate(invalid="ignore"):
        fill = np.nanmedian(stack, axis=0)
    out = src.copy()
    good = ~np.isnan(fill[:, 0])
    out[ys[good], xs[good]] = fill[good]
    bad = mask.copy()
    bad[ys[good], xs[good]] = False
    if bad.any():
        pyr = _pyramid_fill(out, bad)
        out[bad] = pyr[bad]
    a = mask.astype(np.float32)[..., None]
    if feather:
        p = np.pad(a, ((feather, feather), (feather, feather), (0, 0)), mode="edge")
        a = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) * 0.25
        a = np.maximum(a, mask.astype(np.float32)[..., None])
    return np.clip(src * (1 - a) + out * a + 0.5, 0, 255).astype(np.uint8)


def inpaint_local(img, mask, donors, boxes=None, min_peak=0.05):
    """Isi mask per kotak memakai donor frame lain yang digeser lokal.

    Lebih tepat daripada satu geseran global: tiap pojok OSD punya gerak sendiri,
    jadi rotasi/distorsi lensa tidak merusak donor.
    """
    if not mask.any():
        return img
    out = img.astype(np.float32).copy()
    rest = mask.copy()
    boxes = boxes if boxes is not None else _clusters(mask)
    g = _gray(img.astype(np.float32))
    for (y0, y1, x0, x1) in boxes:
        sub = mask[y0:y1, x0:x1]
        if not sub.any():
            continue
        cur = g[y0:y1, x0:x1]
        for donor in donors:
            if not rest[y0:y1, x0:x1].any():
                break
            dg = _gray(donor.astype(np.float32))[y0:y1, x0:x1]
            dy, dx, peak = _phase(dg, cur)
            if peak < min_peak or (dy == 0 and dx == 0):
                continue
            moved = _shift(donor, dy, dx).astype(np.float32)
            valid = rest & ~_shift(mask, dy, dx)
            valid[:y0, :] = False
            valid[y1:, :] = False
            valid[:, :x0] = False
            valid[:, x1:] = False
            if valid.any():
                out[valid] = moved[valid]
                rest &= ~valid
        if not rest[y0:y1, x0:x1].any():
            continue
    if rest.any():
        filled = _pyramid_fill(out, rest)
        out[rest] = filled[rest]
    a = mask.astype(np.float32)[..., None]
    return np.clip(img.astype(np.float32) * (1 - a) + out * a + 0.5, 0, 255).astype(np.uint8)


def apply(src, mask, out_path, crf=12, log=print, temporal=False, buf=8):
    """Tulis video tanpa OSD, resolusi asli, audio disalin dari sumber.

    temporal=True menambah isian dari frame lain (bagus untuk rekaman yang kamera
    bergerak, tapi 3x lebih lambat; default piramida saja).
    """
    w, h, fps = _probe(src)
    tmp = out_path + ".v.mp4"
    enc = subprocess.Popen(
        [FFMPEG, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
         "-pix_fmt", "yuv420p", "-y", tmp],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    n = 0
    history = []            # frame sebelumnya, terdekat di depan
    boxes = _clusters(mask) if temporal else []
    for f in _frames(src, w, h):
        if boxes and history:
            out = inpaint_local(f, mask, history, boxes)
        else:
            out = inpaint(f, mask)
        enc.stdin.write(out.tobytes())
        history.insert(0, f)
        history = history[:buf]
        n += 1
        if n % 500 == 0:
            log(f"  osd {n} frame")
    enc.stdin.close()
    enc.wait()
    if enc.returncode != 0:
        raise RuntimeError("encode tahap OSD gagal")
    subprocess.run([FFMPEG, "-v", "error", "-i", tmp, "-i", src, "-map", "0:v:0",
                    "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                    "-movflags", "+faststart", "-y", out_path], check=True)
    os.unlink(tmp)
    log(f"  osd selesai: {n} frame -> {out_path}")
    return out_path


def main():
    import argparse
    ap = argparse.ArgumentParser(description="hapus OSD dari rekaman FPV")
    ap.add_argument("input")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--mask", default=None, help="tulis/baca mask .npy")
    ap.add_argument("--samples", type=int, default=180)
    ap.add_argument("--preview", default=None, help="simpan PNG overlay mask")
    a = ap.parse_args()
    mask, info = detect(a.input, samples=a.samples, verbose=True)
    if a.mask:
        np.save(a.mask, mask)
    if a.preview:
        w, h, _ = _probe(a.input)
        from PIL import Image
        fr = next(_frames(a.input, w, h))
        over = fr.copy()
        over[mask] = (over[mask] * 0.3 + np.array([255, 0, 0]) * 0.7).astype(np.uint8)
        Image.fromarray(over).save(a.preview)
    out = a.out or os.path.splitext(a.input)[0] + "-noosd.mp4"
    apply(a.input, mask, out)
    print("hasil:", out)


if __name__ == "__main__":
    main()
