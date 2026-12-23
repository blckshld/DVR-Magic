"""gpu_env.py — siapkan DLL CUDA/cuDNN dan pilih backend onnxruntime.

NVIDIA: onnxruntime-gpu butuh cudart, cublas, dan cudnn. DLL itu tidak
terdaftar di PATH sistem, tetapi paket torch membawanya di
site-packages\\torch\\lib. Tanpa baris ini CUDAExecutionProvider gagal dibuat
("Require cuDNN 9.* and CUDA 13.*") dan render jatuh ke CPU.

AMD / Intel (Arc, UHD): kalau folder ``ort_dml`` ada di sebelah exe (installer
membundel onnxruntime-directml), folder itu ditaruh paling depan sys.path
supaya ``import onnxruntime`` memuat build DirectML — jadi RIFE dan SR tetap
lewat GPU. Pilihan bisa dipaksa dengan env DVR_ORT=cuda|dml (untuk uji).

Dipanggil sekali saat modul diimpor; aman kalau torch tidak ada.
"""
import os
import sys
import threading

_DIPILIH = None          # "CUDA" atau "DirectML"

# DirectML: dua sesi yang berjalan bersamaan dari dua thread pernah memicu
# access violation di onnxruntime. Semua sess.run DML diserialkan lewat lock ini.
KUNCI_DML = threading.RLock()


def _ada_nvidia():
    """Deteksi driver NVIDIA tanpa perlu DLL CUDA (nvidia-smi lalu WMI)."""
    try:
        import shutil
        if shutil.which("nvidia-smi"):
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        import subprocess
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_VideoController).Name"],
            capture_output=True, text=True, timeout=12,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return "nvidia" in (r.stdout or "").lower()
    except Exception:  # noqa: BLE001
        return False


def _folder_dml():
    """Folder yang berisi paket onnxruntime DirectML (kalau dibundel)."""
    base = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__))
    exe_dir = os.path.dirname(os.path.abspath(sys.executable))
    for c in (os.path.join(base, "ort_dml"),
              os.path.join(base, "_internal", "ort_dml"),
              os.path.join(exe_dir, "ort_dml"),
              os.path.join(exe_dir, "_internal", "ort_dml")):
        if os.path.isdir(os.path.join(c, "onnxruntime")):
            return c
    return None


def pakai_dml():
    """True kalau backend DirectML yang dipilih."""
    return _DIPILIH == "DirectML"


def backend():
    return _DIPILIH or "CUDA"


def _siapkan_cuda():
    cands = []
    try:
        import site
        for sp in list(getattr(site, "getsitepackages", lambda: [])() or []):
            cands.append(os.path.join(sp, "torch", "lib"))
    except Exception:  # noqa: BLE001
        pass
    for p in sys.path:
        if p:
            cands.append(os.path.join(p, "torch", "lib"))
    cands.append(r"C:\Python314\Lib\site-packages\torch\lib")
    for d in cands:
        if d and os.path.isdir(d):
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass
            return d
    return None


def _pasang_ort_dml(dml):
    """Daftarkan paket onnxruntime milik ort_dml sebagai sys.modules['onnxruntime'].

    Di aplikasi beku (PyInstaller) modul onnxruntime-gpu sudah ada di dalam arsip
    PYZ sehingga sys.path saja belum tentu menang; memuatnya eksplisit lewat
    path menjamin build DirectML yang terpakai, bukan build CUDA.
    """
    pkg = os.path.join(dml, "onnxruntime")
    init = os.path.join(pkg, "__init__.py")
    if not os.path.isfile(init):
        return False
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "onnxruntime", init, submodule_search_locations=[pkg])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["onnxruntime"] = mod
        spec.loader.exec_module(mod)
        return True
    except Exception:  # noqa: BLE001
        sys.modules.pop("onnxruntime", None)
        return False


def prepare():
    global _DIPILIH
    dml = _folder_dml()
    want = (os.environ.get("DVR_ORT") or "").strip().lower()
    if want == "dml" and dml:
        _DIPILIH = "DirectML"
    elif want == "cuda":
        _DIPILIH = "CUDA"
    elif _ada_nvidia():
        _DIPILIH = "CUDA"
    elif dml:
        _DIPILIH = "DirectML"
    else:
        _DIPILIH = "CUDA"
    if _DIPILIH == "DirectML":
        if dml not in sys.path:
            sys.path.insert(0, dml)
        if not _pasang_ort_dml(dml):
            _DIPILIH = "CUDA"
            return _siapkan_cuda()
        return None
    return _siapkan_cuda()


prepare()
