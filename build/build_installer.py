"""Build installer DVR Magic dengan Inno Setup.

Aturan penting:
- HANYA hapus artefak installer untuk VERSI YANG SEDANG DIBANGUN.
  Jangan pernah menghapus semua *.exe di folder installer: rilis sebelumnya
  (mis. 1.1.0) harus tetap ada sebagai arsip/pembanding.

Pemakaian:
    python build_installer.py [versi]

Tanpa argumen, versi dibaca dari #define Versi di dvrmagic.iss.
"""
import glob
import os
import re
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ISS = os.path.join(HERE, "dvrmagic.iss")
OUT_DIR = os.path.join(HERE, "installer")


def iscc_path():
    base = os.environ.get("LOCALAPPDATA", "")
    kandidat = glob.glob(os.path.join(base, "Programs", "Inno Setup*", "ISCC.exe"))
    kandidat += glob.glob(r"C:\Program Files (x86)\Inno Setup*\ISCC.exe")
    kandidat += glob.glob(r"C:\Program Files\Inno Setup*\ISCC.exe")
    if not kandidat:
        raise SystemExit("ISCC.exe tidak ditemukan")
    return kandidat[0]


def versi_dari_iss(path):
    isi = open(path, encoding="utf-8").read()
    m = re.search(r'#define\s+Versi\s+"([^"]+)"', isi)
    if not m:
        raise SystemExit("tidak bisa membaca #define Versi dari " + path)
    return m.group(1)


def main():
    versi = sys.argv[1] if len(sys.argv) > 1 else versi_dari_iss(ISS)
    target = "DVRMagic-Setup-%s.exe" % versi
    print("versi target :", versi)
    print("file target  :", target)

    os.makedirs(OUT_DIR, exist_ok=True)

    # HANYA file dengan versi ini yang dihapus (idempoten kalau build diulang)
    dihapus = []
    for f in glob.glob(os.path.join(OUT_DIR, "*.exe")):
        if os.path.basename(f) == target:
            os.remove(f)
            dihapus.append(os.path.basename(f))
    print("artefak lama yang dihapus:", dihapus or "(tidak ada)")

    lain = [os.path.basename(f) for f in glob.glob(os.path.join(OUT_DIR, "*.exe"))]
    if lain:
        print("installer lain yang DIPERTAHANKAN:", ", ".join(sorted(lain)))

    r = subprocess.run([iscc_path(), ISS], capture_output=True, text=True, timeout=1700)
    for baris in (r.stdout or "").splitlines():
        if any(x in baris for x in ("Successful", "Error", "Warning", "Compiling")):
            print(baris.strip())
    print("RC", r.returncode)

    hasil = os.path.join(OUT_DIR, target)
    if os.path.exists(hasil):
        print("HASIL %s  %.0f MB (%d byte)"
              % (target, os.path.getsize(hasil) / (1024 * 1024), os.path.getsize(hasil)))
    else:
        print("HASIL TIDAK DITEMUKAN:", hasil)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
