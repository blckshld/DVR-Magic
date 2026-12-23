"""Sembunyikan jendela console setiap proses anak (ffmpeg, ffprobe, python).

Di Windows, proses anak console (ffmpeg.exe) yang dijalankan dari pythonw.exe
akan membuka jendela cmd sendiri. Modul ini menambal subprocess.Popen dan
subprocess.run supaya selalu memakai CREATE_NO_WINDOW.

Cukup `import nowin` sekali sebelum ada pemanggilan subprocess.
"""
import os
import subprocess

if os.name == "nt":
    _CREATE_NO_WINDOW = 0x08000000
    _STARTF_USESHOWWINDOW = 0x00000001
    _SW_HIDE = 0

    class _Popen(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            flags = kwargs.get("creationflags") or 0
            kwargs["creationflags"] = flags | _CREATE_NO_WINDOW
            if kwargs.get("startupinfo") is None:
                si = subprocess.STARTUPINFO()
                si.dwFlags |= _STARTF_USESHOWWINDOW
                si.wShowWindow = _SW_HIDE
                kwargs["startupinfo"] = si
            super().__init__(*args, **kwargs)

    _run = subprocess.run

    def _run_hidden(*args, **kwargs):
        flags = kwargs.get("creationflags") or 0
        kwargs["creationflags"] = flags | _CREATE_NO_WINDOW
        return _run(*args, **kwargs)

    subprocess.Popen = _Popen
    subprocess.run = _run_hidden
