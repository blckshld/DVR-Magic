# -*- mode: python ; coding: utf-8 -*-
# DVR Magic — bundel portable penuh (Python ikut di dalam, tanpa torch).
# torch sengaja tidak dibundel: hanya dipakai kelas opsional TorchYUV/TorchRife
# yang punya fallback NumPy/ONNX. Hemat ~4,2 GB.
import os

APP = os.environ.get("DVR_APP") or os.path.abspath(os.path.join(SPECPATH, "..", "app"))
CKPT = os.path.join(APP, "ckpts")

# Model yang SENGAJA tidak dibundel (tetap ada di repo dev):
#   rife49.pth                      -> hanya untuk TorchEngine; torch tidak dibundel
#   RealESRGAN_x2plus.onnx          -> fp32 hanya dipakai kalau fp16 TIDAK ADA
#   rife49_u8_1440x960.onnx         -> artefak export, tak ada kode runtime yang merujuk
#   rife49_fp16_1440x960.onnx       -> idem
# Hemat ~105 MB. Kalau salah satu dibutuhkan lagi, hapus dari daftar ini.
EXCLUDE_CKPTS = {
    # digantikan versi _f32gs_sh (GridSample + unsharp di dalam graf)
    "rife49_fp16.onnx",
    "rife49_fp16_f32gs.onnx",
    "rife49_nhwc_720x480.onnx",
    "rife49_nhwc_1080x720.onnx",
    "rife49_nhwc_1440x960.onnx",
    "rife49_nhwc_720x480_f32gs.onnx",
    "rife49_nhwc_1080x720_f32gs.onnx",
    "rife49_nhwc_1440x960_f32gs.onnx",
    # tidak dipakai runtime
    "rife49.pth",
    "RealESRGAN_x2plus.onnx",
    "rife49_u8_1440x960.onnx",
    "rife49_fp16_1440x960.onnx",
    # arsip/eksperimen 1280x960: .full 148 MB, .slim/.slim10mb 10,8 MB,
    # _dedup/_slim duplikat. Yang dipakai runtime: rife49_nhwc_1280x960_f32gs_sh.onnx
    "rife49_nhwc_1280x960_f32gs_sh.full.onnx",
    "rife49_nhwc_1280x960_f32gs_sh.slim10mb.onnx",
    "rife49_nhwc_1280x960_f32gs_sh_dedup.onnx",
    "rife49_nhwc_1280x960_f32gs_sh_slim.onnx",
}

ckpt_files = []
_dilewati = []
if os.path.isdir(CKPT):
    for f in sorted(os.listdir(CKPT)):
        p = os.path.join(CKPT, f)
        if not os.path.isfile(p):
            continue
        if f in EXCLUDE_CKPTS:
            _dilewati.append(f)
            continue
        ckpt_files.append((p, "ckpts"))
if _dilewati:
    print("[spec] ckpts dikecualikan: " + ", ".join(_dilewati))

# tkinterdnd2: hanya bawa tkdnd Windows (hemat ~1,8 MB dari 12 platform)
import glob as _glob

_dnd = []
try:
    import tkinterdnd2 as _td
    _dnd_base = os.path.dirname(_td.__file__)
    for _dir in ("tkdnd\\win-x64", "tkdnd\\win-x64-tcl9"):
        _src = os.path.join(_dnd_base, _dir)
        if os.path.isdir(_src):
            for _f in os.listdir(_src):
                _p = os.path.join(_src, _f)
                if os.path.isfile(_p):
                    _dnd.append((_p, os.path.join("tkinterdnd2", _dir)))
except Exception:
    pass

datas = [
    (os.path.join(APP, "bahasa.py"), "."),
    (os.path.join(APP, "cuda_pack.py"), "."),
    (os.path.join(APP, "donasi.py"), "."),
    (os.path.join(APP, "chroma_fix.py"), "."),
] + ckpt_files + _dnd

# modul aplikasi yang diimpor dinamis/indirect
hidden = [
    "dvr_core", "gpu_rife", "enhance", "rife_arch", "bahasa", "donasi",
    "nowin", "sv_ttk", "qrcode", "PIL", "PIL.Image",
    "tkinterdnd2", "tkinterdnd2.TkinterDnD", "cuda_pack", "chroma_fix",
    "onnxruntime", "onnxruntime.capi", "numpy", "tkinter", "tkinter.ttk",
    "tkinter.filedialog", "tkinter.messagebox",
]

a = Analysis(
    [os.path.join(APP, "win_run.py")],
    pathex=[APP],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch", "torchaudio", "torchvision", "sympy", "matplotlib",
        "scipy", "pandas", "IPython", "jupyter", "pytest", "setuptools",
        "sqlite3", "test", "unittest",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DVRMagic",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="DVRMagic",
)
