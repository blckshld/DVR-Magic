"""cuda_pack.py — deteksi CUDA jujur + pemasangan CUDA Runtime Pack.

Prinsip: JANGAN percaya get_available_providers() saja. Itu hanya bilang
provider terdaftar, bukan bahwa inisialisasi CUDA benar-benar berhasil.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

CUDA_DLLS = (
    "cublasLt64_12.dll",
    "cudnn_engines_precompiled64_9.dll",
    "cufft64_11.dll",
    "cublas64_12.dll",
    "cudnn_ops64_9.dll",
    "cudnn_heuristic64_9.dll",
    "cudnn_engines_runtime_compiled64_9.dll",
    "cudnn_graph64_9.dll",
    "cudart64_12.dll",
    "cudnn64_9.dll",
)

# Aset dirilis di GitHub Releases tag cuda-pack-v1 (dipakai ulang semua versi 1.1.x).
# Kosong = aplikasi hanya menerima pemasangan dari file .zip lokal.
CUDA_PACK_URL = ("https://github.com/blckshld/DVR-Magic/releases/download/"
                 "cuda-pack-v1/DVRMagic-CUDA-Pack-cu12-cudnn9.zip")
CUDA_PACK_SHA_URL = CUDA_PACK_URL + ".sha256" if CUDA_PACK_URL else ""
# sha256 arsip cuda-pack-v1. Tag itu statis (isi tidak pernah berubah), jadi
# konstanta ini dipakai kalau sidecar .sha256 tidak bisa diambil dari server.
CUDA_PACK_SHA256 = "baade1f373cd930a0998f27bc5642997c6319e4f57e0b7facb362316a4378f9c"

_HANDLE = []


def app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def kandidat_folder():
    """Folder yang diperiksa untuk DLL CUDA, urut prioritas."""
    out = []
    if os.environ.get("DVR_CUDA_DIR"):
        out.append(os.environ["DVR_CUDA_DIR"])
    local = os.environ.get("LOCALAPPDATA")
    if local:
        out.append(os.path.join(local, "DVRMagic", "cuda"))
    out.append(os.path.join(app_dir(), "cuda"))
    return out


def folder_cuda_aktif():
    for d in kandidat_folder():
        if os.path.isdir(d) and any(f.lower().endswith(".dll") for f in os.listdir(d)):
            return d
    return None


def daftarkan_dll_path():
    """Daftarkan folder CUDA ke DLL search path SEBELUM onnxruntime diimpor."""
    dipakai = []
    for d in kandidat_folder():
        if not os.path.isdir(d):
            continue
        try:
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
        except Exception:  # noqa: BLE001
            pass
        if hasattr(os, "add_dll_directory"):
            try:
                _HANDLE.append(os.add_dll_directory(d))
                dipakai.append(d)
            except OSError:
                pass
        else:
            dipakai.append(d)
    return dipakai


def dll_hilang():
    """DLL minimal yang belum ditemukan di folder CUDA mana pun."""
    kumpulan = set()
    for d in kandidat_folder():
        if os.path.isdir(d):
            for f in os.listdir(d):
                kumpulan.add(f.lower())
    return [f for f in CUDA_DLLS if f.lower() not in kumpulan]


def ada_gpu_nvidia():
    """Deteksi GPU NVIDIA tanpa butuh DLL CUDA.

    Sumber: nvidia-smi (ikut driver), lalu WMI nama GPU.
    """
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode == 0 and r.stdout.strip():
            return True, r.stdout.strip().splitlines()[0].strip()
    except Exception:  # noqa: BLE001
        pass
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_VideoController).Name"],
            capture_output=True, text=True, timeout=12,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        nama = [x.strip() for x in (r.stdout or "").splitlines() if x.strip()]
        for n in nama:
            if "nvidia" in n.lower():
                return True, n
        if nama:
            return False, nama[0]
    except Exception:  # noqa: BLE001
        pass
    return False, ""


def uji_cuda_nyata():
    """Buat sesi ORT kecil dan lihat provider yang BENAR-BENAR dipakai.

    Mengembalikan (aktif: bool, keterangan: str, provider: str).
    """
    # gpu_env menambahkan folder DLL CUDA/cuDNN (mis. torch/lib) ke PATH.
    # Tanpa ini deteksi memberi false negative walau CUDA sebenarnya sehat.
    try:
        import gpu_env  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    try:
        import onnxruntime as ort
    except Exception as e:  # noqa: BLE001
        return False, "onnxruntime gagal diimpor: %s" % e, ""

    tersedia = ort.get_available_providers()
    if "CUDAExecutionProvider" not in tersedia:
        return False, "CUDAExecutionProvider tidak terdaftar (DLL CUDA belum ada)", ""

    # bikin model 1x1 trivial supaya inisialisasi CUDA benar-benar dijalankan
    try:
        import numpy as np
        from onnx import TensorProto, helper  # type: ignore
        g = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])], "cek",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 8
        blob = m.SerializeToString()
    except Exception:  # noqa: BLE001
        blob = None

    try:
        if blob is not None:
            so = ort.SessionOptions()
            so.log_severity_level = 3
            sess = ort.InferenceSession(blob, sess_options=so,
                                        providers=["CUDAExecutionProvider",
                                                   "CPUExecutionProvider"])
            dipakai = sess.get_providers()
            if dipakai and dipakai[0] == "CUDAExecutionProvider":
                return True, "CUDA aktif", "CUDAExecutionProvider"
            return False, "CUDA terdaftar tetapi sesi jatuh ke %s" % (dipakai[0] if dipakai else "?"), \
                (dipakai[0] if dipakai else "")
    except Exception as e:  # noqa: BLE001
        return False, "inisialisasi CUDA gagal: %s" % str(e)[:200], ""

    # fallback: tidak bisa membuat model mini, anggap terdaftar saja
    return True, "CUDA terdaftar", "CUDAExecutionProvider"


def status_gpu():
    """Ringkasan kondisi GPU untuk ditampilkan jujur ke pengguna."""
    ada, nama = ada_gpu_nvidia()
    aktif, pesan, provider = uji_cuda_nyata()
    hilang = dll_hilang()
    return {
        "ada_gpu_nvidia": ada,
        "nama_gpu": nama,
        "cuda_aktif": aktif,
        "provider": provider,
        "pesan": pesan,
        "dll_hilang": hilang,
        "folder_cuda": folder_cuda_aktif(),
        "pack_url": CUDA_PACK_URL,
    }


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_harapan(timeout=20):
    """sha256 yang diharapkan untuk CUDA Pack: sidecar server, jatuh ke konstanta."""
    if CUDA_PACK_SHA_URL:
        try:
            req = urllib.request.Request(CUDA_PACK_SHA_URL,
                                         headers={"User-Agent": "DVRMagic-CudaPack"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                kata = r.read(256).decode("utf-8", "replace").split()
            if kata and len(kata[0]) == 64:
                return kata[0].lower()
        except Exception:  # noqa: BLE001
            pass
    return CUDA_PACK_SHA256


def unduh_pack(tujuan=None, progres=None, batal=None, timeout=30):
    """Unduh CUDA Pack dari CUDA_PACK_URL lalu verifikasi SHA-256.

    progres(sudah_byte, total_byte) dipanggil tiap ±1 MB (total 0 kalau server
    tidak mengirim Content-Length). batal = threading.Event untuk menghentikan.
    Return (ok, path_zip | pesan_gagal).
    """
    if not CUDA_PACK_URL:
        return False, "CUDA_PACK_URL kosong; pasang dari file .zip lokal"
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    folder = os.path.join(base, "DVRMagic", "unduhan")
    os.makedirs(folder, exist_ok=True)
    tujuan = tujuan or os.path.join(folder, os.path.basename(CUDA_PACK_URL))
    part = tujuan + ".part"
    harap = sha_harapan()
    try:
        req = urllib.request.Request(CUDA_PACK_URL,
                                     headers={"User-Agent": "DVRMagic-CudaPack"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            total = int(r.headers.get("Content-Length") or 0)
            sudah = 0
            with open(part, "wb") as f:
                while True:
                    if batal is not None and batal.is_set():
                        f.close()
                        os.remove(part)
                        return False, "dibatalkan"
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    sudah += len(b)
                    if progres:
                        progres(sudah, total)
    except Exception as e:  # noqa: BLE001
        try:
            if os.path.exists(part):
                os.remove(part)
        except OSError:
            pass
        return False, "gagal mengunduh: %s" % str(e)[:200]

    if total and sudah != total:
        os.remove(part)
        return False, "unduhan terputus: %d dari %d byte" % (sudah, total)

    dapat = _sha_file(part)
    if dapat.lower() != harap.lower():
        os.remove(part)
        return False, "SHA-256 tidak cocok (%s… vs %s…)" % (dapat[:16], harap[:16])

    os.replace(part, tujuan)
    try:
        with open(tujuan + ".sha256", "w", encoding="utf-8") as fp:
            fp.write("%s  %s\n" % (harap, os.path.basename(tujuan)))
    except OSError:
        pass
    return True, tujuan


def unduh_dan_pasang(progres=None, batal=None):
    """Unduh → verifikasi SHA-256 → ekstrak. Zip dihapus setelah berhasil."""
    ok, hasil = unduh_pack(progres=progres, batal=batal)
    if not ok:
        return False, hasil
    ok, info = pasang_pack(hasil)
    if ok:
        try:
            os.remove(hasil)
            if os.path.exists(hasil + ".sha256"):
                os.remove(hasil + ".sha256")
        except OSError:
            pass
    return ok, info


def verifikasi_sha256(path, sha_path):
    """Bandingkan isi file dengan .sha256 di sebelahnya. True kalau cocok."""
    if not os.path.exists(sha_path):
        return None, "file .sha256 tidak ada"
    isi = open(sha_path, encoding="utf-8").read().split()
    if not isi:
        return None, "file .sha256 kosong"
    harap = isi[0].strip().lower()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    dapat = h.hexdigest()
    return (dapat == harap), "%s vs %s" % (dapat[:16], harap[:16])


def pasang_pack(zip_path, sha_path=None):
    """Ekstrak CUDA Pack ke %LOCALAPPDATA%\\DVRMagic\\cuda. Return (ok, pesan)."""
    if not os.path.exists(zip_path):
        return False, "file tidak ditemukan"

    if sha_path and os.path.exists(sha_path):
        cocok, detail = verifikasi_sha256(zip_path, sha_path)
        if cocok is False:
            return False, "SHA-256 tidak cocok (%s)" % detail

    # kalau .sha256 tidak disediakan, cari berdampingan
    if sha_path is None:
        calon = zip_path + ".sha256"
        if os.path.exists(calon):
            cocok, detail = verifikasi_sha256(zip_path, calon)
            if cocok is False:
                return False, "SHA-256 tidak cocok (%s)" % detail

    tujuan = os.path.join(os.environ.get("LOCALAPPDATA", tempfile.gettempdir()),
                          "DVRMagic", "cuda")
    os.makedirs(tujuan, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_path) as z:
            nama = z.namelist()
            if not any(n.lower().endswith(".dll") for n in nama):
                return False, "zip tidak berisi DLL"
            for n in nama:
                # cegah zip-slip
                target = os.path.abspath(os.path.join(tujuan, n))
                if not target.startswith(os.path.abspath(tujuan)):
                    return False, "zip berisi path tidak aman: %s" % n
                if n.endswith("/"):
                    os.makedirs(target, exist_ok=True)
                    continue
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with z.open(n) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
    except Exception as e:  # noqa: BLE001
        return False, "gagal ekstrak: %s" % str(e)[:200]

    hilang = dll_hilang()
    if hilang:
        return False, "masih kurang: %s" % ", ".join(hilang[:4])
    return True, tujuan


def paketkan_pack(sumber_dir, out_zip, dll_list=None):
    """Buat zip CUDA Pack + .sha256 dari 10 DLL minimal."""
    dll_list = dll_list or CUDA_DLLS
    kurang = [f for f in dll_list if not os.path.exists(os.path.join(sumber_dir, f))]
    if kurang:
        return False, "DLL tidak ditemukan: %s" % ", ".join(kurang)
    os.makedirs(os.path.dirname(out_zip) or ".", exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in dll_list:
            z.write(os.path.join(sumber_dir, f), arcname=f)
    h = hashlib.sha256()
    with open(out_zip, "rb") as fp:
        for b in iter(lambda: fp.read(1 << 20), b""):
            h.update(b)
    sha = h.hexdigest()
    with open(out_zip + ".sha256", "w", encoding="utf-8") as fp:
        fp.write("%s  %s\n" % (sha, os.path.basename(out_zip)))
    return True, sha


if __name__ == "__main__":
    import json
    print(json.dumps(status_gpu(), indent=2, ensure_ascii=False))
