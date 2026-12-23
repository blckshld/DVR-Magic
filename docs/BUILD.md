# Build dari sumber (Windows)

## Alat yang perlu dipasang

- Python 3.14 di `C:\Python314` (3.12+ juga boleh, sesuaikan path).
- Inno Setup 6 (`ISCC.exe`), cari otomatis di `%LOCALAPPDATA%\Programs\Inno Setup*`
  atau `C:\Program Files (x86)\Inno Setup*`.
- ffmpeg Windows build di `D:\dvr-magic\ffmpeg\bin\` (lihat `MODEL.md`).
- Model di `D:\dvr-magic\app\ckpts\` (lihat `MODEL.md`).

## Paket Python

```bat
C:\Python314\python.exe -m pip install numpy pyinstaller onnxruntime-gpu sv-ttk
C:\Python314\python.exe -m pip install pillow qrcode tkinterdnd2
```

(`torch` **tidak** dipasang untuk build: spec sengaja mengecualikannya, hemat ~4,2 GB.)

## Tata letak folder di mesin build

```
D:\dvr-magic\
  app\          <- salin semua .py repo ini (root, tanpa build/ dan docs/)
  app\ckpts\    <- model ONNX
  ffmpeg\bin\   <- ffmpeg.exe, ffprobe.exe
  _build\       <- spec, iss, bat, folder kerja
    dist\DVRMagic\    (hasil PyInstaller)
    work\
    installer\        (hasil setup.exe)
```

Salin `build\DVRMagicPortable.spec`, `build\dvrmagic.iss`, `build\build_installer.py`,
`build\run_build2.bat`, dan `docs\BACA-INI.txt` ke `D:\dvr-magic\_build\`.

## Langkah build

1. Naikkan versi (kalau rilis baru) di `build\dvrmagic.iss`:

   ```
   #define Versi "1.1.10"
   ```

2. Jalankan PyInstaller:

   ```bat
   D:\dvr-magic\_build\run_build2.bat
   ```

   Isinya:

   ```bat
   cd /d D:\dvr-magic\_build
   del /q build.log build.err 2>nul
   C:\Python314\python.exe -m PyInstaller --noconfirm ^
       --distpath D:\dvr-magic\_build\dist ^
       --workpath D:\dvr-magic\_build\work ^
       D:\dvr-magic\_build\DVRMagicPortable.spec 1> build.log 2> build.err
   if errorlevel 1 (echo EXIT=1>> build.log) else (echo EXIT=0>> build.log)
   ```

   Selesai ditandai `EXIT=0` di `build.log`.

3. **Salin ffmpeg** (spec tidak memasukkannya):

   ```powershell
   Copy-Item -Recurse -Force D:\dvr-magic\ffmpeg D:\dvr-magic\_build\dist\DVRMagic\ffmpeg
   ```

4. **Salin `ort_dml`** (paket `onnxruntime-directml`, 629 berkas, untuk GPU AMD/Intel).
   `pip install onnxruntime-gpu` di mesin build tidak memuatnya, jadi ambil paketnya sekali:

   ```bat
   C:\Python314\python.exe -m pip download --no-deps onnxruntime-directml==1.24.4 -d D:\dvr-magic\_build\ort_dml_dl
   C:\Python314\python.exe -m pip install --no-deps --target D:\dvr-magic\_build\ort_dml onnxruntime-directml==1.24.4
   ```

   Lalu tiap kali build:

   ```powershell
   Copy-Item -Recurse -Force D:\dvr-magic\_build\ort_dml D:\dvr-magic\_build\dist\DVRMagic\ort_dml
   ```

   Tanpa langkah ini installer tetap jalan di NVIDIA tetapi pengguna AMD/Intel tidak
   dapat DirectML. Cek: `Test-Path ...\dist\DVRMagic\ort_dml\onnxruntime\capi\DirectML.dll`.

5. Bikin installer (jalankan `build_installer.py` DARI folder `_build`, karena script
   mencari `dvrmagic.iss` di folder tempat ia berada):

   ```bat
   copy D:\dvr-magic\app\build_installer.py D:\dvr-magic\_build\build_installer.py
   C:\Python314\python.exe D:\dvr-magic\_build\build_installer.py
   ```

   Script ini memanggil `ISCC.exe`, hanya menghapus `DVRMagic-Setup-<versi>.exe`
   milik versi yang sedang dibangun, dan mempertahankan rilis lama.

   Hasil: `D:\dvr-magic\_build\installer\DVRMagic-Setup-1.1.10.exe`.

5. Uji installer di PC lain (atau VM) sebelum dibagikan:

   ```bat
   DVRMagic-Setup-1.1.10.exe /VERYSILENT
   ```

   Cek registry `HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\*`
   → `DisplayVersion` = 1.1.10.

## Jebakan yang sudah kena

- **ffmpeg tidak ikut** kalau lupa langkah 3 → app jalan tapi render gagal
  `ffmpeg.exe tidak ditemukan`.
- **Jangan menambah baris `Source` ffmpeg kedua** di `.iss`: dulu pernah
  double-bundle dan `EstimatedSize` di registry jadi ~330 MB.
- **`source_contract` / `torch`**: kalau torch ikut dibundel, ukuran meledak
  ~4 GB dan jalur YUV GPU aktif — build stabil tanpa torch.
- Build yang gagal di tengah meninggalkan `dist\DVRMagic` lama; `--noconfirm`
  membersihkannya, tapi pastikan `build.log` ada `EXIT=0` sebelum lanjut.
