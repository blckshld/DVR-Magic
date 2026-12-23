"""enhance.py — perbaikan di dalam frame sehat untuk DVR Magic.

Dua tahap, keduanya jalan di resolusi sumber SEBELUM RIFE:

1. StreakFix — garis pelangi / robekan warna / kilatan baris di dalam frame yang
   masih "hidup". Dasar: temporal median 3 frame. Piksel diganti HANYA bila dua
   tetangga sepakat (|prev-next| kecil) sementara frame tengah menyimpang jauh.
   Syarat "tetangga sepakat" itu yang membuat benda bergerak tidak ikut dihapus.

2. SR — super-resolution Real-ESRGAN x2 lewat ONNX (DirectML), pengganti
   `scale=lanczos`. Terukur: noise area datar 1,74 -> 0,75, tepi 72,6 -> 73,8.

3. SparkleFix — butir warna 1-3 px yang muncul acak di langit/area rata
   (noise temporal DVR). Beda dengan StreakFix: tidak mensyaratkan lonjakan
   saturasi, cukup piksel menyimpang dari kedua tetangga waktu sementara
   tetangga itu sendiri mirip. Uji klip sintetis: galat 0,546 -> 0,062 (-89%),
   area objek bergerak tidak rusak (0,513 -> 0,089).
"""
from __future__ import annotations

import os

import numpy as np


# Reduksi kanal lewat bidang 2D, bukan .max(axis=2): pada array RGB berselang
# numpy harus melompati stride 3, terukur 5-10 ms per reduksi di 640x240 —
# sendiri. Lewat irisan kanal jadi di bawah 1 ms, hasilnya identik.
def _max3(a):
    return np.maximum(np.maximum(a[..., 0], a[..., 1]), a[..., 2])


def _min3(a):
    return np.minimum(np.minimum(a[..., 0], a[..., 1]), a[..., 2])


def _median3(prev, cur, nxt):
    """Median per kanal 3 frame tanpa sort, tetap uint8."""
    return np.maximum(np.minimum(prev, nxt),
                      np.minimum(np.maximum(prev, nxt), cur))


def _absmax3(a, b):
    """max kanal |a-b| untuk uint8 tanpa cast; max-min tidak pernah negatif."""
    d0 = np.maximum(a[..., 0], b[..., 0]) - np.minimum(a[..., 0], b[..., 0])
    d1 = np.maximum(a[..., 1], b[..., 1]) - np.minimum(a[..., 1], b[..., 1])
    d2 = np.maximum(a[..., 2], b[..., 2]) - np.minimum(a[..., 2], b[..., 2])
    return np.maximum(np.maximum(d0, d1), d2)

class StreakFix:
    """Temporal-median streak repair dengan tunda 1 frame.

    Pakai:
        sf = StreakFix()
        for f in frames:
            out = sf.push(f)      # list 0..1 frame
        for f in sf.flush():
            ...
    """

    def __init__(self, diff_thresh=46, agree_thresh=14, chroma_thresh=30,
                 min_chroma=18):
        self.diff_thresh = diff_thresh      # seberapa jauh frame tengah boleh menyimpang
        self.agree_thresh = agree_thresh    # seberapa mirip prev & next (gerak kecil)
        self.chroma_thresh = chroma_thresh  # kelebihan saturasi vs median
        self.min_chroma = min_chroma        # abaikan area yang memang sudah berwarna
        self.prev = None
        self.cur = None
        self.stat = {"pixels": 0, "frames": 0}

    @staticmethod
    def _chroma(a):
        """Saturasi kasar: max(R,G,B) - min(R,G,B), int16."""
        return _max3(a).astype(np.int16) - _min3(a).astype(np.int16)

    def _fix(self, prev, cur, nxt):
        # median 3 per kanal, tanpa sort: med = max(min(a,b), min(max(a,b), c))
        med = _median3(prev, cur, nxt)
        dev = _absmax3(cur, med)
        agree = _absmax3(prev, nxt)

        # streak warna: saturasi frame tengah jauh di atas median
        cs = self._chroma(cur)
        ms = self._chroma(med)
        chroma_hit = (cs > ms + self.chroma_thresh) & (cs > self.min_chroma)

        mask = (agree < self.agree_thresh) & (
            (dev > self.diff_thresh) | (chroma_hit & (dev > self.diff_thresh // 3)))
        npx = int(mask.sum())
        if npx == 0:
            return cur, 0

        out = cur.copy()
        out[mask] = med[mask]
        return out, npx

    def push(self, frame):
        """Masukkan frame baru, dapat 0 atau 1 frame hasil."""
        if self.cur is None:
            self.cur = frame
            return []
        if self.prev is None:
            # frame pertama belum punya tetangga kiri: lewatkan apa adanya
            first, self.prev, self.cur = self.cur, self.cur, frame
            return [first]
        fixed, npx = self._fix(self.prev, self.cur, frame)
        self.stat["pixels"] += npx
        self.stat["frames"] += 1 if npx else 0
        self.prev, self.cur = self.cur, frame
        return [fixed]

    def flush(self):
        if self.prev is not None and self.cur is not None:
            self.prev, self.cur = self.cur, None
            return [self.prev]
        if self.cur is not None:
            out = [self.cur]
            self.cur = None
            return out
        return []


# --------------------------------------------------------------- sparkle ---
class SparkleFix:
    """Buang butir warna 1-3 px yang acak antar-frame.

    Sama seperti StreakFix (tunda 1 frame, median temporal 3 frame) tapi tanpa
    syarat lonjakan saturasi: butir DVR warnanya bisa pudar, jadi yang dipakai
    hanya "menyimpang dari kedua tetangga, sementara kedua tetangga mirip".

    thresh=28 : seberapa jauh piksel harus menyimpang dari median (0-255)
    agree=18  : seberapa mirip prev & next; kalau lebih besar, ada gerakan asli
                di situ, jadi piksel dibiarkan.
    """

    def __init__(self, thresh=28, agree=18):
        self.thresh = thresh
        self.agree = agree
        self.prev = None
        self.cur = None
        self.stat = {"pixels": 0, "frames": 0}

    def _fix(self, prev, cur, nxt):
        med = _median3(prev, cur, nxt)
        dev = _absmax3(cur, med)
        agree = _absmax3(prev, nxt)
        mask = (dev > self.thresh) & (agree < self.agree)
        npx = int(mask.sum())
        if npx == 0:
            return cur, 0
        out = cur.copy()
        out[mask] = med[mask]
        return out, npx

    def push(self, frame):
        if self.cur is None:
            self.cur = frame
            return []
        if self.prev is None:
            first, self.prev, self.cur = self.cur, self.cur, frame
            return [first]
        fixed, npx = self._fix(self.prev, self.cur, frame)
        self.stat["pixels"] += npx
        self.stat["frames"] += 1 if npx else 0
        self.prev, self.cur = self.cur, frame
        return [fixed]

    def flush(self):
        if self.prev is not None and self.cur is not None:
            self.prev, self.cur = self.cur, None
            return [self.prev]
        if self.cur is not None:
            out = [self.cur]
            self.cur = None
            return out
        return []


# --------------------------------------------------------------- super-res ---
class SR:
    """Real-ESRGAN x2 via ONNX Runtime. Panggil objek langsung."""

    NAMES = ("RealESRGAN_x2plus_fp16.onnx", "RealESRGAN_x2plus.onnx")

    def __init__(self, model=None, ckpts=None, providers=None):
        import gpu_env  # noqa: F401  (DLL CUDA/cuDNN)
        import onnxruntime as ort
        base = ckpts or os.path.join(os.path.dirname(os.path.abspath(__file__)), "ckpts")
        path = model
        if not path:
            for n in self.NAMES:
                p = os.path.join(base, n)
                if os.path.exists(p):
                    path = p
                    break
        if not path or not os.path.exists(path):
            raise FileNotFoundError("model SR tidak ada di ckpts/")
        self.path = path
        # Hanya minta provider yang benar-benar terpasang. Paket onnxruntime-gpu
        # tidak punya DirectML; memintanya memicu UserWarning di setiap render.
        if providers:
            prov = providers
        else:
            _ada = ort.get_available_providers()
            prov = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider",
                                "CPUExecutionProvider") if p in _ada]
            if not prov:
                prov = ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if "DmlExecutionProvider" in prov:
            so.enable_mem_pattern = False   # DirectML: graph statis
        try:
            self.sess = ort.InferenceSession(path, sess_options=so, providers=prov)
        except Exception:  # noqa: BLE001 — provider GPU gagal, jangan matikan render
            self.sess = ort.InferenceSession(path, sess_options=so,
                                             providers=["CPUExecutionProvider"])
        self.providers = self.sess.get_providers()
        self.kunci = None
        if "DmlExecutionProvider" in self.providers:
            import gpu_env
            self.kunci = gpu_env.KUNCI_DML
        self.inp = self.sess.get_inputs()[0].name

    def __call__(self, img):
        h, w = img.shape[:2]
        x = np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))[None]
        kunci = getattr(self, "kunci", None)
        if kunci is None:
            y = self.sess.run(None, {self.inp: x})[0][0]
        else:
            with kunci:
                y = self.sess.run(None, {self.inp: x})[0][0]
        y = np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8)
        y = np.ascontiguousarray(np.transpose(y, (1, 2, 0)))
        return y[: h * 2, : w * 2]
