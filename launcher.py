"""Launcher tipis DVR Magic: buka GUI pakai Python yang sudah terpasang di PC ini.

Dibungkus PyInstaller jadi DVRMagic.exe supaya bisa dobel klik.
Kalau Python tidak ada di C:\\Python314, launcher mencari pythonw.exe di PATH.
"""
import os
import shutil
import subprocess
import sys

BASE = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(BASE, "win_run.py")


def find_python():
    for cand in (r"C:\Python314\pythonw.exe", r"C:\Python314\python.exe"):
        if os.path.exists(cand):
            return cand
    for name in ("pythonw.exe", "python.exe"):
        p = shutil.which(name)
        if p:
            return p
    return None


def main():
    if not os.path.exists(APP):
        subprocess.run(["mshta",
                        "javascript:alert('win_run.py tidak ditemukan di folder aplikasi.')"])
        return 1
    exe = find_python()
    if not exe:
        subprocess.run(["mshta",
                        "javascript:alert('Python tidak ditemukan. Pasang Python 3.14 di C:\\\\Python314.')"])
        return 1
    subprocess.Popen([exe, APP], cwd=os.path.dirname(APP))
    return 0


if __name__ == "__main__":
    sys.exit(main())
