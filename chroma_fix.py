"""chroma_fix.py — pembersih chroma glitch/rainbow statis untuk DVR analog (v5).

Bekerja LANGSUNG di plane U/V (yuv420p, 1/2 resolusi: 320x120 untuk 640x240).
Luma (plane Y) hanya dibaca sebagai pengaman, tidak pernah diubah dan tidak ada
konversi bolak-balik RGB: piksel yang tidak bertanda tidak disentuh sama sekali.

Dua mekanisme:

  1. SPASIAL (rainbow statis, mis. Klip A 26:29 / t~6,4 s): chroma diganti
     rata-rata 9x9 lokal kalau menyimpang jauh dari lingkungannya DAN
     lingkungan itu sendiri hampir netral. Bintik/pita palsu di atas area abu-abu
     hilang, bidang warna asli (tembok merah, bendera) tidak pudar karena
     lingkungannya memang berwarna.
  2. TEMPORAL (artefak berkedip): chroma diganti median 3 frame (sebelum, kini,
     sesudah) di piksel yang chromanya berubah antar-frame padahal lumanya diam.

Kekuatan dua tingkat (LEVELS):
  1 = konservatif (ambang tinggi, geser maks 12 level)
  2 = kuat         (ambang rendah, geser maks 30 level, boleh menyentuh bidang
                    yang sedikit berwarna)

Opt-in: hanya aktif kalau DVR_CHROMA_FIX=1 (default mati).
Target biaya: < 3 ms/frame CPU di plane 320x120.
"""
import os

import numpy as np

LEVELS = {
    1: {"t_resid": 14, "sat_max": 30, "t_temp": 6, "max_shift": 12,
        "max_frac": 0.08, "box": 9, "lum_hi": 232},
    2: {"t_resid": 8, "sat_max": 48, "t_temp": 4, "max_shift": 30,
        "max_frac": 0.25, "box": 9, "lum_hi": 238},
}
DEFAULT_LEVEL = 1
LUM_LO, LUM_HI = 20, 245


def enabled():
    """Opt-in lewat DVR_CHROMA_FIX=1 (default: mati)."""
    return os.environ.get("DVR_CHROMA_FIX", "").strip().lower() in ("1", "true", "yes")


def level_from_env():
    try:
        lv = int(os.environ.get("DVR_CHROMA_LEVEL", DEFAULT_LEVEL))
    except ValueError:
        lv = DEFAULT_LEVEL
    return lv if lv in LEVELS else DEFAULT_LEVEL


def split_yuv420(buf, w, h):
    """Frame yuv420p mentah -> (y (h,w), u (h/2,w/2), v (h/2,w/2)) uint8 view."""
    n = w * h
    y = np.frombuffer(buf, np.uint8, n)
    u = np.frombuffer(buf, np.uint8, n // 4, offset=n)
    v = np.frombuffer(buf, np.uint8, n // 4, offset=n + n // 4)
    return (y.reshape(h, w), u.reshape(h // 2, w // 2), v.reshape(h // 2, w // 2))


def merge_yuv420(y, u, v):
    """Kebalikan split_yuv420: tiga plane -> satu buffer yuv420p."""
    return np.concatenate([np.ascontiguousarray(y).ravel(),
                           np.ascontiguousarray(u).ravel(),
                           np.ascontiguousarray(v).ravel()])


def _med3(a, b, c):
    return np.minimum(np.maximum(np.minimum(a, b), c), np.maximum(a, b))


def _box(p, k):
    """Rata-rata k x k (edge-replicate) di plane 1/2, lewat integral image.

    Padding tepi diisi manual (bukan np.pad) dan cumsum-nya in-place: 0,34 ms
    per plane 320x120 di PC uji, vs 0,55 ms versi np.pad.
    """
    r = k // 2
    h, w = p.shape
    qp = np.empty((h + 2 * r, w + 2 * r), np.int32)
    qp[r:r + h, r:r + w] = p
    qp[:r] = qp[r]
    qp[r + h:] = qp[r + h - 1]
    qp[:, :r] = qp[:, r:r + 1]
    qp[:, r + w:] = qp[:, r + w - 1:r + w]
    ii = np.zeros((h + 2 * r + 1, w + 2 * r + 1), np.int32)
    acc = ii[1:, 1:]
    np.cumsum(qp, axis=0, out=acc)
    np.cumsum(acc, axis=1, out=acc)
    s = ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]
    return (s // (k * k)).astype(np.int16)


def fix_planes(y, u, v, prev=None, next_=None, level=DEFAULT_LEVEL, max_frac=None):
    """Perbaiki chroma di plane U/V.

    y: plane luma (h,w) uint8 (hanya untuk pengaman ekstrem/OSD).
    u, v: plane chroma (h/2,w/2) uint8.
    prev/next_: (u,v) frame tetangga, opsional (untuk bagian temporal).
    -> (u2, v2, mask, info)
    """
    P = LEVELS.get(level, LEVELS[DEFAULT_LEVEL])
    ys = y[::2, ::2] if y.shape == (u.shape[0] * 2, u.shape[1] * 2) else y
    ui = u.astype(np.int16)
    vi = v.astype(np.int16)
    mu = _box(ui, P["box"])
    mv = _box(vi, P["box"])
    # residu terhadap lingkungan + netralitas lingkungan + luma ekstrem
    m = np.abs(ui - mu)
    m += np.abs(vi - mv)
    m = m > P["t_resid"]
    s = np.abs(mu - 128)
    s += np.abs(mv - 128)
    m &= s < P["sat_max"]
    lum_ok = ys > LUM_LO
    lum_ok &= ys < P.get("lum_hi", LUM_HI)
    m &= lum_ok

    u2 = ui.copy()
    v2 = vi.copy()
    np.copyto(u2, mu, where=m)
    np.copyto(v2, mv, where=m)
    if prev is not None and next_ is not None:
        pu, pv = prev
        nu, nv = next_
        pu = pu.astype(np.int16, copy=False) if pu.dtype != np.int16 else pu
        pv = pv.astype(np.int16, copy=False) if pv.dtype != np.int16 else pv
        nu = nu.astype(np.int16, copy=False) if nu.dtype != np.int16 else nu
        nv = nv.astype(np.int16, copy=False) if nv.dtype != np.int16 else nv
        med_u = _med3(pu, ui, nu)
        med_v = _med3(pv, vi, nv)
        mt = np.abs(ui - med_u)
        mt += np.abs(vi - med_v)
        mt = (mt > P["t_temp"]) & lum_ok
        if mt.any():
            np.copyto(u2, _med3(pu, u2, nu), where=mt)
            np.copyto(v2, _med3(pv, v2, nv), where=mt)
            m |= mt

    info = {"level": level, "frac_raw": float(m.mean()), "capped": False}
    if max_frac is None:
        max_frac = P["max_frac"]
    if info["frac_raw"] > max_frac:           # batasi: simpan deviasi terbesar
        dev = np.abs(u2 - ui)
        dev += np.abs(v2 - vi)
        thr = np.percentile(dev[m], 100.0 * (1.0 - max_frac / info["frac_raw"]))
        m &= (dev >= thr)
        np.copyto(u2, ui, where=~m)
        np.copyto(v2, vi, where=~m)
        info["capped"] = True
    if not m.any():
        return u.copy(), v.copy(), m, info
    du = u2 - ui
    np.clip(du, -P["max_shift"], P["max_shift"], out=du)
    du *= m
    dv = v2 - vi
    np.clip(dv, -P["max_shift"], P["max_shift"], out=dv)
    dv *= m
    uo = ui + du
    np.clip(uo, 0, 255, out=uo)
    vo = vi + dv
    np.clip(vo, 0, 255, out=vo)
    info.update({"frac": float(m.mean()), "fixed": int(m.sum()),
                 "du_mean": float(np.abs(du).sum()) / max(int(m.sum()), 1),
                 "dv_mean": float(np.abs(dv).sum()) / max(int(m.sum()), 1)})
    return uo.astype(np.uint8), vo.astype(np.uint8), m, info


def apply_yuv(y, u, v, prev=None, next_=None, level=None, max_frac=None):
    """Jalur produksi: satu frame yuv420p. -> (u2, v2, info)."""
    lv = level or level_from_env()
    if not enabled():
        return u, v, {"enabled": False, "level": lv}
    u2, v2, _mask, info = fix_planes(y, u, v, prev, next_, lv, max_frac)
    info["enabled"] = True
    return u2, v2, info


# ------------------------------------------------------------------ legacy ---
def _uv_from_rgb(a):
    """RGB uint8 (H,W,3) -> (y,u,v) di grid 1/2, khusus alat uji lama."""
    h = a[::2, ::2]
    r = h[..., 0].astype(np.int16)
    g = h[..., 1].astype(np.int16)
    b = h[..., 2].astype(np.int16)
    y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16
    u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128
    v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128
    return y.astype(np.uint8), u.astype(np.uint8), v.astype(np.uint8)


def apply(frame, prev=None, next_=None, level=None, max_frac=None):
    """Versi RGB (uji/kompatibilitas): hanya delta chroma yang ditulis balik,
    jadi luma hasil hitungan BT.601 tetap utuh."""
    lv = level or level_from_env()
    status = {"enabled": enabled(), "level": lv, "frac": 0.0, "fixed": 0}
    if not status["enabled"]:
        return frame, status
    y, u, v = _uv_from_rgb(frame)
    pp = (_uv_from_rgb(prev)[1:] if prev is not None and not hasattr(prev[0], "shape") else prev)
    pn = (_uv_from_rgb(next_)[1:] if next_ is not None and not hasattr(next_[0], "shape") else next_)
    u2, v2, mask, info = fix_planes(y, u, v, pp, pn, lv, max_frac)
    status.update(info)
    if not mask.any():
        return frame, status
    du = (u2.astype(np.int16) - u)
    dv = (v2.astype(np.int16) - v)
    rows = np.flatnonzero(mask.any(axis=1))
    r0, r1 = int(rows[0]) * 2, (int(rows[-1]) + 1) * 2
    a = frame[r0:r1].astype(np.int16)
    hh, ww = du.shape[0], du.shape[1]
    for c, d in ((0, (179 * dv) >> 8), (1, -((44 * du + 91 * dv) >> 8)), (2, (227 * du) >> 8)):
        ch = a[..., c]
        for dy in (0, 1):
            for dx in (0, 1):
                sl = ch[dy:dy + hh * 2:2, dx:dx + ww * 2:2]
                sl += d[: sl.shape[0], : sl.shape[1]]
                np.clip(sl, 0, 255, out=sl)
    out = frame.copy()
    out[r0:r1] = a.astype(np.uint8)
    return out, status


def stats(frames):
    """Deteksi saja pada deretan frame RGB berurutan (untuk laporan)."""
    import time
    ratios, times = [], []
    for i in range(1, len(frames) - 1):
        y, u, v = _uv_from_rgb(frames[i])
        pu, pv = _uv_from_rgb(frames[i - 1])[1:]
        nu, nv = _uv_from_rgb(frames[i + 1])[1:]
        t0 = time.perf_counter()
        _u, _v, mask, _i = fix_planes(y, u, v, (pu, pv), (nu, nv), level_from_env())
        times.append((time.perf_counter() - t0) * 1000.0)
        ratios.append(float(mask.mean()))
    if not ratios:
        return {"frames": 0}
    return {"frames": len(ratios), "frac_mean": round(float(np.mean(ratios)), 4),
            "frac_p95": round(float(np.percentile(ratios, 95)), 4),
            "ms_median": round(float(np.median(times)), 2),
            "ms_p95": round(float(np.percentile(times, 95)), 2)}