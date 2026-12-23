"""gpu_rife.py — frame generation RIFE 4.7 lewat ONNX Runtime (CUDA/DirectML/CPU).

Dipakai win_run.py sebagai modul (run()) atau proses terpisah (stdin/stdout rgb24).

Yang dikerjakan:
  * interpolasi 2x (30 -> 60 fps) memakai RIFE
  * regenerasi frame rusak (kedip hitam/putih, static semut, roll) memakai RIFE
    pada timestep pecahan, untuk gap 1-3 frame di antara dua frame sehat
  * scene-cut guard: pasangan frame yang bedanya ekstrem tidak diinterpolasi,
    frame sehat diduplikasi supaya tidak muncul hantu/bayangan
  * progress_callback(processed, total, fps) dipanggil tiap selesai 1 batch

Protokol pipe: rgb24 berurutan, tanpa header. Tidak butuh torch.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# satu exe (PyInstaller): aset di _MEIPASS, tapi model boleh di sebelah exe
_EXEDIR = (os.path.dirname(os.path.abspath(sys.executable))
           if getattr(sys, "frozen", False) else HERE)
SEARCH_DIRS = tuple(d for d in dict.fromkeys((_EXEDIR, HERE)) if d)
# Model RIFE. Yang _f32gs adalah varian yang GridSample-nya dipaksa float32
# supaya dapat kernel CUDA (varian float16 jatuh ke CPU: 34 ms -> 2570 ms/frame).
# fp16 polos tetap didaftar sebagai cadangan kalau _f32gs tidak ada.
CANDIDATE_MODELS = (
    "ckpts/rife49_fp16_f32gs_sh.onnx",     # unsharp sudah difusi ke graf
    "ckpts/rife49_fp16_f32gs.onnx",
    "ckpts/rife49_fp16.onnx",
    "ckpts/rife49_opset17.onnx",
    "ckpts/rife49.onnx",
)
PREFERRED_PROVIDERS = (
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "CPUExecutionProvider",
)
DEFAULT_CUT_THRESH = 0.38   # rata-rata |selisih| 0..1; gerak cepat cuma ~0,14
MAX_REGEN_GAP = 3           # di atas ini: regen rekursif (bisect), bukan satu lompatan
HARD_MAX_GAP = 24           # di atas ini baru menyerah: duplikasi frame sehat
GEN_SHARPEN = 0.35          # unsharp halus, HANYA frame sisipan RIFE (yang lebih lembut)


# ---------------------------------------------------------------- backend ---
def available_providers():
    import gpu_env  # noqa: F401  (DLL CUDA/cuDNN)
    import onnxruntime as ort
    avail = ort.get_available_providers()
    use = [p for p in PREFERRED_PROVIDERS if p in avail]
    return use or ["CPUExecutionProvider"]


def backend_name(providers=None):
    try:
        p = (providers or available_providers())[0]
    except Exception:  # noqa: BLE001
        return "CPU"
    return {"CUDAExecutionProvider": "CUDA",
            "DmlExecutionProvider": "DirectML",
            "CPUExecutionProvider": "CPU"}.get(p, p)


def _sharpen_gen(a, amount=GEN_SHARPEN):
    """Unsharp 3x3 (binomial) untuk frame hasil RIFE yang secara alami lebih lembut.

    Radius 1 piksel, amount kecil: menaikkan akutansi tanpa halo. Frame asli
    tidak disentuh, jadi tidak ada penajaman bertumpuk.
    """
    if amount <= 0:
        return a
    q = int(round(amount * 256))            # fixed point 8-bit
    f = a.astype(np.int16)
    p = np.pad(f, ((1, 1), (1, 1), (0, 0)), mode="edge")
    blur = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
            + np.int16(4) * f + np.int16(4)) >> np.int16(3)
    out = f + (((f - blur) * np.int16(q)) >> np.int16(8))
    return np.clip(out, 0, 255).astype(np.uint8)


def find_model(explicit=None):
    if explicit and os.path.exists(explicit):
        return explicit
    for base in SEARCH_DIRS:
        for rel in CANDIDATE_MODELS:
            p = os.path.join(base, rel)
            if os.path.exists(p):
                return p
    raise FileNotFoundError("model RIFE .onnx tidak ada di ckpts/")


def find_fast_model(w, h):
    """Model NHWC statis untuk resolusi tertentu (jalur tercepat), kalau ada."""
    for pola in ("ckpts/rife49_nhwc_%dx%d_f32gs_sh.onnx",
                 "ckpts/rife49_nhwc_%dx%d_f32gs.onnx",
                 "ckpts/rife49_nhwc_%dx%d.onnx"):
        name = pola % (w, h)
        for base in SEARCH_DIRS:
            p = os.path.join(base, name)
            if os.path.exists(p):
                return p
    return None


class TorchEngine:
    """RIFE lewat PyTorch CUDA. 30-35x lebih cepat dari jalur ONNX di PC ini.

    Ekspor ONNX dari RIFE 4.7 membuat operasi warp/grid turun ke kernel lambat
    (300 ms/frame di 1280x480); model PyTorch aslinya 9 ms di kartu yang sama.
    Antarmuka sama dengan Engine: infer(a, b, ts) -> list frame uint8.
    """

    def __init__(self, model=None, res=None):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA torch tidak tersedia")
        sys.path.insert(0, HERE)
        self._torch = torch
        if "comfy.model_management" not in sys.modules:
            try:
                import comfy.model_management  # noqa: F401
            except Exception:  # noqa: BLE001 — rife_arch hanya butuh get_torch_device
                import types
                pkg = types.ModuleType("comfy")
                mm = types.ModuleType("comfy.model_management")
                mm.get_torch_device = lambda: torch.device("cuda:0")
                pkg.model_management = mm
                sys.modules["comfy"] = pkg
                sys.modules["comfy.model_management"] = mm
        from rife_arch import IFNet
        net = IFNet(arch_ver="4.7")
        sd = torch.load(os.path.join(HERE, "ckpts", "rife49.pth"), map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        net.load_state_dict(sd, strict=False)
        self.net = net.eval().half().to("cuda")
        self.providers = ["CUDAExecutionProvider"]
        self.path = os.path.join(HERE, "ckpts", "rife49.pth")
        self.nhwc = False
        self.dtype = np.float16

    def infer(self, a, b, ts):
        torch = self._torch
        with torch.inference_mode():
            ta = torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2)
            tb = torch.from_numpy(np.ascontiguousarray(b)).permute(0, 3, 1, 2)
            ta = ta.to("cuda", non_blocking=True).half().div_(255.0)
            tb = tb.to("cuda", non_blocking=True).half().div_(255.0)
            t = torch.tensor(ts, dtype=torch.float16, device="cuda").reshape(-1, 1, 1, 1)
            out = self.net(ta, tb, timestep=t, training=False,
                           fastmode=True, ensemble=False)
            if isinstance(out, (list, tuple)):
                out = out[0]
            out = out.clamp_(0.0, 1.0).mul_(255.0).to(torch.uint8)
            arr = out.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        return [np.ascontiguousarray(x) for x in arr]


def make_engine(model=None, res=None):
    """Pilih backend: model NHWC statis (paling cepat), lalu torch, lalu ONNX.

    DVR_RIFE_BACKEND=torch / onnx / auto memaksa pilihan. Model NHWC statis
    `_f32gs_sh` (grid Sample float32 + unsharp di graf) lebih cepat dari torch
    di resolusi yang punya modelnya, jadi dicoba lebih dulu.
    """
    pref = os.environ.get("DVR_RIFE_BACKEND", "auto").strip().lower()
    if pref in ("auto", "onnx") and res and not model and find_fast_model(res[0], res[1]):
        try:
            return Engine(None, res=res)
        except Exception as e:  # noqa: BLE001
            if pref == "onnx":
                raise
            print("  model NHWC statis gagal (%s), coba backend lain" % str(e)[:120])
    if pref in ("torch", "auto"):
        try:
            return TorchEngine(model=model, res=res)
        except Exception as e:  # noqa: BLE001
            if pref == "torch":
                raise
            print("  torch tidak dipakai (%s), balik ke ONNX" % str(e)[:120])
    return Engine(model, res=res)


class Engine:
    """Satu sesi ONNX Runtime, dipakai ulang sepanjang klip."""

    def __init__(self, model=None, providers=None, res=None):
        import gpu_env  # noqa: F401  (DLL CUDA/cuDNN)
        import onnxruntime as ort
        self.providers = providers or available_providers()
        path = None
        if res:
            fast = find_fast_model(res[0], res[1])
            if fast and not model:
                path = fast
        path = path or find_model(model)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.providers and self.providers[0] == "DmlExecutionProvider":
            so.enable_mem_pattern = False   # DirectML: graph statis, mem pattern dimatikan
        try:
            self.sess = ort.InferenceSession(path, so, providers=self.providers)
            self.path = path
        except Exception:  # noqa: BLE001 — fp16 tidak didukung backend, pakai fp32
            path = find_model(os.path.join(HERE, "ckpts", "rife49_opset17.onnx"))
            try:
                self.sess = ort.InferenceSession(path, so, providers=self.providers)
            except Exception:  # noqa: BLE001 — terakhir: CPU
                self.providers = ["CPUExecutionProvider"]
                self.sess = ort.InferenceSession(path, so, providers=self.providers)
            self.path = path
        # Apakah unsharp sudah difusi ke graf? Kalau ya, lewati versi CPU.
        self.sharpen_fused = False
        try:
            _meta = self.sess.get_modelmeta().custom_metadata_map or {}
            if "sharpen_fused" in _meta:
                self.sharpen_fused = str(_meta["sharpen_fused"]).strip() == "1"
            else:
                # metadata tidak ditulis: nama file _sh menandakan unsharp sudah di graf
                self.sharpen_fused = "_sh." in os.path.basename(self.path).lower()
        except Exception:                                    # noqa: BLE001
            self.sharpen_fused = "_sh." in os.path.basename(self.path).lower()
        # Model NHWC statis (uint8 masuk, uint8 keluar): nol konversi di Python.
        self.nhwc = self.sess.get_inputs()[0].name == "img0_nhwc"
        self.shape = None
        if self.nhwc:
            sh = self.sess.get_inputs()[0].shape      # (1, H, W, 3)
            self.shape = (int(sh[1]), int(sh[2]))
        self.dtype = np.float16 if "fp16" in os.path.basename(self.path) else np.float32
        if self.nhwc:
            tp = self.sess.get_inputs()[-1].type          # timestep
            self.dtype = np.float16 if "float16" in tp else np.float32
        # Tabel konversi byte->0..1 sekali saja; menghindari float32 perantara
        # (transpose + astype float32 + bagi + astype fp16 = ~60 ms per batch 6).
        self._lut = (np.arange(256, dtype=np.float32) / 255.0).astype(self.dtype)
        self.kunci = None
        if self.providers and self.providers[0] == "DmlExecutionProvider":
            import gpu_env
            self.kunci = gpu_env.KUNCI_DML

    def _to_nchw(self, a):
        """uint8 (N,H,W,3) -> (N,3,H,W) dtype model, lewat lookup table.

        Transpose dulu lalu satu lookup: 13,5 ms vs 34,1 ms kalau per-kanal
        (nilai identik bit-per-bit; diukur 1280x960 batch 1).
        """
        return self._lut[np.ascontiguousarray(a.transpose(0, 3, 1, 2))]

    def infer(self, a, b, ts):
        kunci = getattr(self, "kunci", None)
        if kunci is None:
            return self._infer(a, b, ts)
        with kunci:
            return self._infer(a, b, ts)

    def _infer(self, a, b, ts):
        """a, b: uint8 (N,H,W,3) -> list of hasil (H,W,3) uint8, timestep sesuai."""
        dt = self.dtype
        if self.nhwc:
            res = []
            for i, tv in enumerate(ts):
                o = self.sess.run(None, {
                    "img0_nhwc": a[i][None],
                    "img1_nhwc": b[i][None],
                    "timestep": np.asarray([tv], dtype=dt).reshape(1, 1, 1, 1),
                })[0]
                res.append(o[0])
            return res
        t = np.asarray(ts, dtype=dt).reshape(-1, 1, 1, 1)
        out = self.sess.run(None, {"img0": self._to_nchw(a),
                                   "img1": self._to_nchw(b), "timestep": t})[0]
        # fp16 (N,3,H,W) -> uint8 (N,H,W,3). Aritmetika NumPy fp16 lambat
        # (114,5 ms/frame di 1280x960; lihat PROTOKOL-BENCHMARK-FASE2.md §6),
        # jadi hitung di float32: clip in-place, lalu satu pass ke uint8.
        # ascontiguousarray wajib: astype() default order='K' mempertahankan
        # layout transpose (N,H,W,3) yang tidak C-contiguous, lalu emit()
        # mengirim arr.data lewat memoryview ke stdin ffmpeg -> "underlying
        # buffer is not C-contiguous".
        o = np.ascontiguousarray(out.transpose(0, 2, 3, 1), dtype=np.float32)
        np.clip(o, 0.0, 1.0, out=o)
        o *= 255.0
        o += 0.5
        return list(o.astype(np.uint8))


# ------------------------------------------------------------------ util ---
def cut_score(a, b):
    """Rata-rata selisih absolut dua frame (H,W,3) uint8, skala 0..1.

    Sampel 1 dari 4 piksel (stride 2): cukup untuk mendeteksi cut, dan ~4x
    lebih cepat karena tidak menyentuh semua 4 juta piksel per pasangan.
    """
    aa = a[::2, ::2]
    bb = b[::2, ::2]
    return float(np.abs(aa.astype(np.int16) - bb.astype(np.int16)).mean()) / 255.0


def to_yuv420p(arr):
    """RGB HxWx3 uint8 -> planar YUV420P (BT.601 limited), 50% byte lebih kecil.

    Aritmetika integer 16-bit: cukup lebar untuk rentang koefisien BT.601,
    jadi tidak perlu naik ke int32 (int32 ~4x lebih lambat di NumPy).
    """
    a = np.asarray(arr)
    h, w = a.shape[:2]
    r = a[..., 0].astype(np.uint16)
    g = a[..., 1].astype(np.uint16)
    b = a[..., 2].astype(np.uint16)
    y = (((r * np.uint16(66) + g * np.uint16(129) + b * np.uint16(25)
           + np.uint16(128)) >> np.uint16(8)) + np.uint16(16)).astype(np.uint8)
    ri = r.astype(np.int16)
    gi = g.astype(np.int16)
    bi = b.astype(np.int16)
    u = (((np.int16(-38) * ri - np.int16(74) * gi + np.int16(112) * bi
           + np.int16(128)) >> np.int16(8)) + np.int16(128))
    v = (((np.int16(112) * ri - np.int16(94) * gi - np.int16(18) * bi
           + np.int16(128)) >> np.int16(8)) + np.int16(128))
    u = np.clip(u, 0, 255).astype(np.uint8)
    v = np.clip(v, 0, 255).astype(np.uint8)
    u = ((u.reshape(h // 2, 2, w // 2, 2).astype(np.uint16).sum(axis=(1, 3)) + 2) >> 2
         ).astype(np.uint8)
    v = ((v.reshape(h // 2, 2, w // 2, 2).astype(np.uint16).sum(axis=(1, 3)) + 2) >> 2
         ).astype(np.uint8)
    # planar: Y penuh, lalu U dan V masing-masing 1/4 ukuran (bukan setengah lebar)
    out = np.empty(h * w + (h // 2) * (w // 2) * 2, np.uint8)
    n = h * w
    q = (h // 2) * (w // 2)
    out[:n] = y.ravel()
    out[n:n + q] = u.ravel()
    out[n + q:] = v.ravel()
    return out.tobytes()


class TorchYUV:
    """Konversi RGB->YUV420P di GPU. NumPy makan ~65 ms/frame di 1280x960,
    GPU ~1 ms, dan data yang dikirim ke encoder tinggal separuh."""

    def __init__(self):
        import torch
        self.torch = torch
        self.dev = torch.device("cuda:0")
        self._warned = False

    def __call__(self, arr):
        torch = self.torch
        try:
            t = torch.from_numpy(np.ascontiguousarray(arr)).to(self.dev, non_blocking=True)
            f = t.to(torch.float32)
            r, g, b = f[..., 0], f[..., 1], f[..., 2]
            y = (0.257 * r + 0.504 * g + 0.098 * b + 16.0)
            u = (-0.148 * r - 0.291 * g + 0.439 * b + 128.0)
            v = (0.439 * r - 0.368 * g - 0.071 * b + 128.0)
            h, w = y.shape
            yb = y.clamp_(0, 255).to(torch.uint8).reshape(-1)
            uu = torch.nn.functional.avg_pool2d(u.unsqueeze(0).unsqueeze(0), 2)[0, 0]
            vv = torch.nn.functional.avg_pool2d(v.unsqueeze(0).unsqueeze(0), 2)[0, 0]
            plane = torch.cat((yb,
                               uu.clamp_(0, 255).to(torch.uint8).reshape(-1),
                               vv.clamp_(0, 255).to(torch.uint8).reshape(-1)))
            return plane.cpu().numpy().tobytes()
        except Exception:  # noqa: BLE001 — jangan gagalkan render karena ini
            if not self._warned:
                self._warned = True
                print("  konversi YUV lewat GPU gagal, pakai NumPy", file=sys.stderr)
            return to_yuv420p(arr)


_YUV_SINGLETON = []


def _yuv_converter():
    """Pilih konverter RGB->YUV420P: GPU kalau ada torch, kalau tidak NumPy."""
    if _YUV_SINGLETON:
        return _YUV_SINGLETON[0]
    conv = to_yuv420p
    if os.environ.get("DVR_YUV_GPU", "1").strip() != "0":
        try:
            conv = TorchYUV()
        except Exception:  # noqa: BLE001
            conv = to_yuv420p
    _YUV_SINGLETON.append(conv)
    return conv


def plan_pair(gap, interp):
    """Timestep frame yang digenerate antara a dan b (gap = frame rusak di antaranya)."""
    slots = 2 * (gap + 1) if interp else (gap + 1)
    return [j / slots for j in range(1, slots)]


def _fill_recursive(eng, a, b, slots):
    """Isi `slots-1` frame antara a dan b dengan pembelahan berulang (bisect).

    Satu lompatan RIFE untuk celah panjang menghasilkan hantu. Membelah dua
    berulang membuat tiap inferensi hanya menempuh jarak pendek, jadi gerak
    tetap masuk akal sampai gap belasan frame.
    """
    out = []

    def rec(fa, fb, n):
        if n <= 1:
            return
        mid = n // 2
        t = mid / n
        m = eng.infer(fa[None], fb[None], [t])[0]
        rec(fa, m, mid)
        out.append(m)
        rec(m, fb, n - mid)

    rec(a, b, slots)
    return out


def sr_scale(sr):
    return int(getattr(sr, "scale", 2))


def sr_out_size(sr, w, h):
    """(W,H) keluaran SR. Model fusi punya ukuran sendiri (bukan kelipatan 2)."""
    o = getattr(sr, "out_size", None)
    if o:
        return int(o[0]), int(o[1])
    s = sr_scale(sr)
    return w * s, h * s


# --- Biaya terukur (ms/frame) untuk auto-route U1 vs U2 --------------------
# Diukur di PC render (RTX + onnxruntime CUDA, batch 6), 2026-12: lihat PROTOKOL.
SR_MS = {(640, 240, 1280, 960): 12.8, (720, 480, 1280, 960): 42.0,
         (720, 480, 960, 720): 41.3}
SR_X2_MS = 82.7                  # RealESRGAN x2plus dynamic 640x240 -> 1280x480
RIFE_MS = {(1280, 960): 16.4, (1440, 960): 15.6, (720, 480): 10.8}   # NHWC statis
RIFE_TORCH_MS = {(640, 240): 19.0, (960, 720): 35.6, (1280, 960): 51.6}


def _sr_cost(sw, sh, w, h):
    return SR_MS.get((sw, sh, w, h), SR_X2_MS)


def _rife_cost(w, h):
    return RIFE_MS.get((w, h)) or RIFE_TORCH_MS.get((w, h)) or 51.6


def auto_route(sw, sh, w, h):
    """'target' (U1: SR lalu RIFE) atau 'source' (U2: RIFE sumber lalu SR).

    Satuan: ms per 1 frame SUMBER (30->60 fps, 1 frame sisipan per frame sumber).
      U1: SR_in (1x) + RIFE_target (1x)        -> mis. 12,8 + 16,4 = 29,2 ms
      U2: RIFE_src (1x) + SR_in (2x: asli+sisip)-> mis. 19,0 + 25,6 = 44,6 ms
    """
    c1 = _sr_cost(sw, sh, w, h) + _rife_cost(w, h)
    c2 = _rife_cost(sw, sh) + 2 * _sr_cost(sw, sh, w, h)
    # U2 hanya kalau jelas lebih murah (>=20%). Kalau seri, U1 menang kualitas:
    # PSNR +2 dB di uji 30->60 fps, OSD lebih tajam, tanpa ghosting RIFE di half-height.
    return "source" if c2 < 0.8 * c1 else "target"


def _enhance_iter(it, streak, sr, sparkle=None):
    """Terapkan SparkleFix -> StreakFix -> SR pada tiap frame sumber."""
    def _apply(g):
        return sr(g) if sr is not None else g

    for idx, f in it:
        frames = [f]
        if sparkle is not None:
            frames = sparkle.push(frames[0])
        for mid in frames:
            outs = streak.push(mid) if streak is not None else [mid]
            for g in outs:
                yield idx, _apply(g)
    if sparkle is not None:
        for mid in sparkle.flush():
            outs = streak.push(mid) if streak is not None else [mid]
            for g in outs:
                yield idx, _apply(g)
    if streak is not None:
        for g in streak.flush():
            yield idx, _apply(g)


def _prefetch(it, maxsize=8):
    """Baca + SR di thread terpisah supaya tumpang tindih dengan tahap tulis.

    Tanpa ini, main loop bergantian: baca 7 frame (decode+SR) -> tulis 12 frame
    ke encoder. Hasil ukur: 34 s jadi ~22 s untuk klip 6 detik.
    """
    import queue
    import threading

    q = queue.Queue(maxsize=maxsize)
    end = object()

    def worker():
        try:
            for x in it:
                q.put(x)
        except BaseException as e:  # noqa: BLE001 — diteruskan ke main thread
            q.put(e)
        finally:
            q.put(end)

    threading.Thread(target=worker, daemon=True).start()
    while True:
        x = q.get()
        if x is end:
            return
        if isinstance(x, BaseException):
            raise x
        yield x


def _kept_iter(read, nbytes, h, w, total, dropped):
    """Generator frame sehat: (indeks_sumber, ndarray HxWx3)."""
    for i in range(total):
        buf = read(nbytes)
        if not buf or len(buf) < nbytes:
            return
        if i in dropped:
            continue
        yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)


def run(read, write, w, h, total_frames, bat=6, interp=True, dropped=(),
        cut_thresh=DEFAULT_CUT_THRESH, model=None, engine=None,
        progress_callback=None, stats_path=None, pipe="rgb24",
        gen_sharpen=GEN_SHARPEN, streak=None, sr=None, sparkle=None,
        sr_after=None):
    """Konsumsi rgb24 dari `read`, tulis frame hasil ke `write` (callable bytes).

    `streak`: objek StreakFix (perbaikan garis warna, jalan di resolusi sumber).
    `sr`: objek SR (upscale sebelum RIFE). Kalau ada, RIFE jalan di ukuran
        keluaran SR (`sr_out_size`).
    `sr_after`: objek SR yang dikerjakan SETELAH RIFE (rute U2, rife_at="source"):
        RIFE jalan di resolusi sumber, tiap frame keluaran dilewatkan sr_after.
    `sparkle`: objek SparkleFix (buang butir warna acak, jalan sebelum streak).
    """
    sw, sh = w, h                      # resolusi sumber (yang dibaca dari pipe)
    if sr is not None:
        w, h = sr_out_size(sr, sw, sh)
    eng = engine or make_engine(model=model, res=(w, h))
    if getattr(eng, "providers", ["CPUExecutionProvider"])[:1] == ["CPUExecutionProvider"]:
        bat = min(bat, 2)      # CPU: tensor perantara besar, batch kecil supaya tidak OOM
    nbytes = sw * sh * 3
    dropped = {int(i) for i in dropped} if not isinstance(dropped, set) else dropped
    it = _kept_iter(read, nbytes, sh, sw, total_frames, dropped)
    if streak is not None or sr is not None or sparkle is not None:
        it = _enhance_iter(it, streak, sr, sparkle)
    it = _prefetch(it, maxsize=bat + 4)

    prof = bool(os.environ.get("GPURIFE_PROFILE"))
    acc = {"read": 0.0, "cut": 0.0, "infer": 0.0, "emit": 0.0}
    t0 = time.time()
    emitted = 0
    infer_frames = 0
    processed = 0
    regen = 0
    cuts = 0
    dup_slots = (2 if interp else 1) - 1
    total_pairs = max(total_frames - len(dropped) - 1, 1)

    _yuv = _yuv_converter() if pipe == "yuv420p" else None

    _sharpen_di_graf = bool(getattr(eng, "sharpen_fused", False))

    # --- chroma_fix (opt-in lewat DVR_CHROMA_FIX=1, default MATI) -----------
    # Kalau mati, jalur yuv420p di bawah SAMA PERSIS seperti sebelum fitur ada
    # (tanpa split/merge, byte keluaran identik, tanpa tambahan waktu).
    _cf = None
    _cf_lv = 0
    _cf_prev = None
    _cf_pending = None
    _cf_frames = 0
    _cf_frac_sum = 0.0
    _cf_err = None
    _cf_dead = False
    if pipe == "yuv420p":
        try:
            import chroma_fix as _cfmod
            if _cfmod.enabled():
                _cf = _cfmod
                _cf_lv = _cfmod.level_from_env()
        except Exception as e:                              # noqa: BLE001
            _cf = None
            _cf_err = str(e)[:120]

    def _cf_step(buf):
        """Satu frame yuv420p masuk: perbaiki & tulis frame yang tertahan.

        Jendela 3 frame (prev, ini, next) dibentuk dengan menahan 1 frame, jadi
        frame terakhir ditulis saat flush di akhir run().
        """
        nonlocal _cf_pending, _cf_prev, _cf_frames, _cf_frac_sum, _cf_dead, _cf_err
        cur = _cf.split_yuv420(np.frombuffer(buf, np.uint8), w, h)
        if _cf_pending is None:
            _cf_pending = cur
            return
        py, pu, pv = _cf_pending
        try:
            if _cf_dead:
                raise RuntimeError("dimatikan")
            u2, v2, info = _cf.apply_yuv(py, pu, pv, _cf_prev,
                                         (cur[1], cur[2]), _cf_lv)
            if info.get("enabled"):
                _cf_frames += 1
                _cf_frac_sum += float(info.get("frac", 0.0))
                write(_cf.merge_yuv420(py, u2, v2).tobytes())
            else:
                write(_cf.merge_yuv420(py, pu, pv).tobytes())
        except Exception as e:                              # noqa: BLE001
            if not _cf_dead:
                print("chroma_fix gagal (%s), dimatikan" % str(e)[:120],
                      file=sys.stderr)
                _cf_dead = True
                _cf_err = str(e)[:120]
            write(_cf.merge_yuv420(py, pu, pv).tobytes())
        _cf_prev = (pu, pv)
        _cf_pending = cur

    def _cf_flush_last():
        """Tulis frame terakhir yang tertahan (temporal median: tanpa next)."""
        nonlocal _cf_pending, _cf_frames, _cf_frac_sum
        if _cf_pending is None:
            return
        py, pu, pv = _cf_pending
        _cf_pending = None
        try:
            u2, v2, info = _cf.apply_yuv(py, pu, pv, None, None, _cf_lv)
            if info.get("enabled"):
                _cf_frames += 1
                _cf_frac_sum += float(info.get("frac", 0.0))
                write(_cf.merge_yuv420(py, u2, v2).tobytes())
                return
        except Exception:                                  # noqa: BLE001
            pass
        write(_cf.merge_yuv420(py, pu, pv).tobytes())

    def emit(arr, gen=False):
        nonlocal emitted
        if sr_after is not None:
            arr = sr_after(arr)          # U2: SR sesudah RIFE, sebelum penajaman
        if gen and not _sharpen_di_graf:
            arr = _sharpen_gen(arr, gen_sharpen)
        if pipe == "yuv420p":
            buf = _yuv(arr)
            if _cf is not None:
                _cf_step(buf)
            else:
                write(buf)
        else:
            write(np.ascontiguousarray(arr).data)   # no-op kalau sudah C-contiguous
        emitted += 1

    win = deque()
    exhausted = False
    while not exhausted:
        _tr = time.time()
        while len(win) < bat + 1 and not exhausted:
            try:
                win.append(next(it))
            except StopIteration:
                exhausted = True
        if prof:
            acc["read"] += time.time() - _tr
        if len(win) < 2:
            break

        n_pairs = min(bat, len(win) - 1)
        pairs = []
        ts_list = []
        rec_list = []
        for k in range(n_pairs):
            aidx, a = win[k]
            bidx, b = win[k + 1]
            gap = bidx - aidx - 1
            _tc = time.time()
            _cut = cut_score(a, b) > cut_thresh
            if prof:
                acc["cut"] += time.time() - _tc
            rec = 0
            if _cut:
                cuts += 1
                ts = None                      # duplikasi a
            elif gap > HARD_MAX_GAP:
                ts = []                        # menyerah: duplikasi a
            elif gap > MAX_REGEN_GAP:
                ts = []                        # diisi lewat bisect, bukan satu lompatan
                rec = gap
            else:
                ts = plan_pair(gap, interp)
            if gap > 0 and not _cut and gap <= HARD_MAX_GAP:
                regen += 1
            pairs.append((a, b))
            ts_list.append(ts)
            rec_list.append(rec)

        # kelompokkan permintaan inferensi per timestep
        results = {}
        for t in sorted({round(t, 6) for ts in ts_list if ts for t in ts}):
            group = [(k, tt) for k, ts in enumerate(ts_list) if ts
                     for tt in ts if round(tt, 6) == t]
            # satu (k, tt) hanya butuh satu hasil per k pada t ini
            group = list(dict.fromkeys(group))
            for s in range(0, len(group), bat):
                part = group[s:s + bat]
                A = np.stack([pairs[k][0] for k, _ in part])
                B = np.stack([pairs[k][1] for k, _ in part])
                _ti = time.time()
                outs = eng.infer(A, B, [t] * len(part))
                infer_frames += len(part)
                if prof:
                    acc["infer"] += time.time() - _ti
                for (k, tt), o in zip(part, outs):
                    results[(k, round(tt, 6))] = o

        _te = time.time()
        for k, (a, b) in enumerate(pairs):
            emit(a)
            ts = ts_list[k]
            rec = rec_list[k]
            if rec:
                slots = 2 * (rec + 1) if interp else (rec + 1)
                for fr in _fill_recursive(eng, a, b, slots):
                    emit(fr, gen=True)
            elif ts is None:
                for _ in range(dup_slots):
                    emit(a)
            else:
                for t in ts:
                    emit(results[(k, round(t, 6))], gen=True)

        if prof:
            acc["emit"] += time.time() - _te
        processed += n_pairs
        if progress_callback:
            el = time.time() - t0
            progress_callback(processed, total_pairs,
                              processed / el if el > 0 else 0.0)

        for _ in range(n_pairs):
            win.popleft()

    if win:
        emit(win[-1][1])
    if _cf is not None:
        _cf_flush_last()

    dt = time.time() - t0
    if prof:
        tot = max(sum(acc.values()), 1e-6)
        print("PROFIL  baca %.1f s | cut %.1f s | infer %.1f s | emit %.1f s | total %.1f s"
              % (acc["read"], acc["cut"], acc["infer"], acc["emit"], dt))
        print("PROFIL  porsi: baca %.0f%% cut %.0f%% infer %.0f%% emit %.0f%%"
              % (100 * acc["read"] / tot, 100 * acc["cut"] / tot,
                 100 * acc["infer"] / tot, 100 * acc["emit"] / tot))
    infer_sec = acc["infer"] if prof else None
    stats = {
        "in": total_frames, "out": emitted, "gen": infer_frames, "dropped": len(dropped),
        "regenerated": regen, "scene_cuts": cuts,
        "device": backend_name(eng.providers), "model": os.path.basename(eng.path),
        "pipe": pipe, "sharpen_fused": _sharpen_di_graf,
        "sr_after": sr_after is not None,
        "sec": round(dt, 2), "fps": round(processed / dt, 1) if dt else 0,
        "infer_sec": round(infer_sec, 2) if infer_sec else None,
        "infer_fps": round(infer_frames / infer_sec, 1) if infer_sec else None,
        "chroma_on": _cf is not None,
        "chroma_level": _cf_lv if _cf is not None else 0,
        "chroma_frames": _cf_frames,
        "chroma_frac_pct": (round(100.0 * _cf_frac_sum / _cf_frames, 3)
                            if _cf_frames else 0.0),
        "chroma_err": _cf_err,
    }
    if stats_path:
        try:
            with open(stats_path, "w", encoding="utf-8") as fh:
                json.dump(stats, fh)
        except Exception:  # noqa: BLE001
            pass
    return stats


# -------------------------------------------------------------------- cli ---
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int, required=True)
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--no-interp", action="store_true")
    ap.add_argument("--drop", default="")
    ap.add_argument("--cut", type=float, default=DEFAULT_CUT_THRESH)
    ap.add_argument("--model", default=None)
    ap.add_argument("--stats", default=None)
    a = ap.parse_args(argv)

    dropped = []
    if a.drop:
        with open(a.drop, encoding="utf-8") as fh:
            dropped = json.load(fh)

    def report(p, tot, fps):
        sys.stderr.write("PROGRESS %d %d %.1f\n" % (p, tot, fps))

    st = run(sys.stdin.buffer.read, sys.stdout.buffer.write, a.w, a.h, a.frames,
             bat=a.batch, interp=not a.no_interp, dropped=dropped, cut_thresh=a.cut,
             model=a.model, progress_callback=report, stats_path=a.stats)
    sys.stderr.write("STATS " + json.dumps(st) + "\n")


if __name__ == "__main__":
    main()
