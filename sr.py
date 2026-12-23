"""Super-resolution Real-ESRGAN x2 lewat ONNX Runtime (CUDA/DirectML).

Dipakai DVR Magic untuk menggantikan `scale=lanczos` di jalur preset maksimal.
Input/output: ndarray uint8 HxWx3 (RGB). Ukuran bebas (model dynamic shape).

Jalur utama sekarang model FUSI x4v3 (SR 4x + resize ke target + kuantisasi
uint8 di dalam graf, satu inference). Tersedia untuk pasangan ukuran tertentu;
resolusi lain tetap pakai SR x2 dynamic (fallback).
"""
import os
import re
import numpy as np

MODELS = ("RealESRGAN_x2plus_fp16.onnx", "RealESRGAN_x2plus.onnx")

_FUSE_RE = re.compile(r"^x4v3_fuse_(\d+)x(\d+)_to_(\d+)x(\d+)_fp16\.onnx$")


def _ckpts(ckpts=None):
    return ckpts or os.path.join(os.path.dirname(os.path.abspath(__file__)), "ckpts")


def find_model(ckpts=None):
    base = _ckpts(ckpts)
    for m in MODELS:
        p = os.path.join(base, m)
        if os.path.exists(p):
            return p
    return None


def fused_models(ckpts=None):
    """-> [((iw,ih),(ow,oh),path)] model fusi x4v3 yang ada di ckpts/."""
    base = _ckpts(ckpts)
    out = []
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return out
    for n in names:
        m = _FUSE_RE.match(n)
        if m:
            iw, ih, ow, oh = (int(v) for v in m.groups())
            out.append(((iw, ih), (ow, oh), os.path.join(base, n)))
    return out


def find_fused(in_wh, out_wh=None, ckpts=None):
    """Cari model fusi untuk ukuran masuk (dan keluaran kalau disebut)."""
    for iwh, owh, p in fused_models(ckpts):
        if tuple(in_wh) == iwh and (out_wh is None or tuple(out_wh) == owh):
            return p, iwh, owh
    return None


def find_fused_by_height(in_wh, target_h, aspect=None, tol=0.15, ckpts=None):
    """Model fusi untuk ukuran masuk dengan tinggi keluaran = target_h.

    Dipakai kalau geometri hasil hitungan SAR (mis. 720x480 SAR 1:1 -> 1440x960)
    tidak punya model fusi, padahal ada model fusi 4:3 dengan tinggi sama
    (1280x960). Rekaman NTSC 720x480 memang DAR asli 4:3 (SAR 8:9), jadi
    geometri model fusi lebih benar daripada rasio piksel mentahnya.
    `aspect` = rasio target lama (w/h); ditolak kalau bedanya > tol (relatif).
    """
    for iwh, owh, p in fused_models(ckpts):
        if tuple(in_wh) != iwh or int(owh[1]) != int(target_h):
            continue
        if aspect and abs((owh[0] / float(owh[1])) - aspect) / aspect > tol:
            continue
        return p, iwh, owh
    return None


class SR:
    """Pembungkus sesi ONNX. Panggil objek langsung: SR()(frame) -> frame 2x."""

    def __init__(self, model=None, providers=None, tile=None):
        import gpu_env  # noqa: F401  (DLL CUDA/cuDNN)
        import onnxruntime as ort
        self.path = model or find_model()
        if not self.path:
            raise FileNotFoundError("model SR tidak ada di ckpts/")
        prov = providers or ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
        prov = [p for p in prov if p in ort.get_available_providers()] or ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if "DmlExecutionProvider" in prov:
            so.enable_mem_pattern = False   # DirectML: graph statis
        try:
            self.sess = ort.InferenceSession(self.path, sess_options=so, providers=prov)
        except Exception:  # noqa: BLE001 — provider GPU gagal, jangan matikan render
            self.sess = ort.InferenceSession(self.path, sess_options=so,
                                             providers=["CPUExecutionProvider"])
        self.providers = self.sess.get_providers()
        self.kunci = None
        if "DmlExecutionProvider" in self.providers:
            import gpu_env
            self.kunci = gpu_env.KUNCI_DML
        self.inp = self.sess.get_inputs()[0]
        self.tile = tile
        self._warm = False

    @property
    def scale(self):
        return 2

    def _run(self, x):
        kunci = getattr(self, "kunci", None)
        if kunci is None:
            return self.sess.run(None, {self.inp.name: x})[0]
        with kunci:
            return self.sess.run(None, {self.inp.name: x})[0]

    def __call__(self, img):
        h, w = img.shape[:2]
        x = np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))[None]
        y = self._run(x)[0]
        y = np.transpose(np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8), (1, 2, 0))
        if y.shape[:2] != (h * 2, w * 2):
            y = y[: h * 2, : w * 2]
        return y


class FusedSR:
    """Model x4v3 fusi: uint8 (ih,iw,3) -> uint8 (oh,ow,3), ukuran tetap.

    `out_size` dibaca gpu_rife.sr_out_size; `scale` (x4 nominal) hanya dipakai
    kalau ada pemanggil yang masih memakai sr_scale().
    """

    def __init__(self, spec, providers=None):
        import gpu_env  # noqa: F401  (DLL CUDA/cuDNN)
        import onnxruntime as ort
        self.path, self.in_wh, self.out_wh = spec
        prov = providers or ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
        prov = [p for p in prov if p in ort.get_available_providers()] or ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if "DmlExecutionProvider" in prov:
            so.enable_mem_pattern = False   # DirectML: graph statis
        try:
            self.sess = ort.InferenceSession(self.path, sess_options=so, providers=prov)
        except Exception:  # noqa: BLE001 — provider GPU gagal, jangan matikan render
            self.sess = ort.InferenceSession(self.path, sess_options=so,
                                             providers=["CPUExecutionProvider"])
        self.providers = self.sess.get_providers()
        self.kunci = None
        if "DmlExecutionProvider" in self.providers:
            import gpu_env
            self.kunci = gpu_env.KUNCI_DML
        self.inp = self.sess.get_inputs()[0].name

    @property
    def scale(self):
        return 4

    @property
    def out_size(self):
        return self.out_wh

    def __call__(self, img):
        iw, ih = self.in_wh
        if img.shape[0] != ih or img.shape[1] != iw:
            raise ValueError("FusedSR %dx%d menerima %dx%d"
                             % (iw, ih, img.shape[1], img.shape[0]))
        x = np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))[None]
        kunci = getattr(self, "kunci", None)
        if kunci is None:
            y = self.sess.run(None, {self.inp: x})[0]
        else:
            with kunci:
                y = self.sess.run(None, {self.inp: x})[0]
        return np.ascontiguousarray(y[0])
