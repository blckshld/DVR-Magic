# DVR Magic

[English](README.md) | **Bahasa Indonesia**

Pembersih rekaman DVR / goggles FPV untuk Windows: denoise, perbaiki frame rusak,
upscale, sampai frame generation 60 fps. Semuanya diproses lokal di PC — tidak ada
data yang dikirim keluar.

Dibuat untuk rekaman analog yang buram, bergaris, ada dropout, atau goyang.

## Unduh installer

- Windows 10 1903+ / Windows 11, 64-bit.
- [Rilis terbaru](https://github.com/blckshld/DVR-Magic/releases/latest) — `DVRMagic-Setup-<versi>.exe`.
- GPU NVIDIA: setelah aplikasi terpasang, aplikasi menawarkan tombol **Unduh & Pasang CUDA Pack**
  (~1,2 GB, sekali saja, dari host rilis `cuda-pack-v1`) — unduh, verifikasi SHA-256, dan pasang
  otomatis. Kalau mau manual, unduh [CUDA Pack](https://github.com/blckshld/DVR-Magic/releases/tag/cuda-pack-v1)
  lalu pilih berkas zip lewat tombol "Sudah punya file .zip? Pilih di sini…".
- GPU AMD / Intel: tidak perlu pack — dukungan DirectML sudah ada di dalam installer sejak 1.1.9.

## Fitur

- **Deteksi & perbaikan frame rusak/dropout** — scan frame, tutup lubang dengan RIFE.
- **Denoise** — `hqdn3d` (cepat) atau `atadenoise` (halus, default mode lain).
- **Deinterlace** — `bwdif` untuk rekaman interlaced.
- **Upscale** — RealESRGAN x2 (ONNX) bila ada modelnya, atau lanczos.
- **Frame generation** — RIFE 4.7 (ONNX) untuk 60 fps dan menambal frame hilang.
- **Stabilizer** — `vidstab` (preset Stabil).
- **Pembersih streak / butir warna** — koreksi garis dan sparkle di langit.
- **Encode GPU** — `h264_nvenc` / decode CUDA bila tersedia, fallback CPU.
- **UI dua bahasa** — Indonesia / English.
- **CLI** — bisa dijalankan dari batch atau skrip.

## Empat mode (preset)

| Mode UI (ID / EN) | CLI | Isi |
|---|---|---|
| Cepat / Fast | `--preset cepat` | denoise ringan, fps asli |
| Seimbang / Balanced | `--preset seimbang` | `atadenoise`, upscale 720p, penajam ringan |
| Maksimal / Ultra | `--preset maksimal` | atadenoise, 960p, RIFE 60 fps, SR, streak/sparkle |
| Stabil / Ultra Stabilized | `--preset stabil` | Maksimal + stabilizer kamera |

## Pakai (CLI)

```bat
DVRMagic.exe --cli "D:\rekaman\ANALOG_0002.MP4" --preset maksimal -o "D:\keluaran.mp4"
```

Argumen lengkap:

```
--cli                     jalankan tanpa GUI
--preset {cepat,seimbang,maksimal,stabil}     default: maksimal
--enc auto|gpu|cpu        encoder (default auto)
--hwdec auto|off          decode hardware (default auto)
--pipe auto|yuv420p|rgb24 jalur frame ke ffmpeg
--rife-at auto|target|source
--cas-at post|pre         posisi penajam CAS
--repair / --no-sr / --no-streak / --no-sparkle / --stab
--cut <nilai>             ambang deteksi shot (default 0.38)
--experimental-osd        pembersih OSD (eksperimental)
--lang id|en
-o <output.mp4>
```

## Syarat

- Windows 10/11 x64.
- GPU NVIDIA (CUDA + NVENC) sangat disarankan. Tanpa GPU tetap jalan di CPU, jauh lebih lambat.
- Pengguna akhir **tidak perlu Python** kalau pakai installer (`DVRMagic-Setup-*.exe`).

## Struktur folder

```
win_run.py        aplikasi utama (GUI + CLI + pipeline)
dvr_core.py       inti: scan frame, susun filter ffmpeg, audio
gpu_rife.py       frame generation RIFE via onnxruntime
rife_arch.py      arsitektur RIFE (untuk ekspor ONNX)
sr.py             super-resolution RealESRGAN (ONNX)
enhance.py        perbaikan streak & pembersih butir warna
osd.py            pembersih OSD (eksperimental)
chroma_fix.py     koreksi chroma
cuda_pack.py      paket DLL CUDA/cuDNN
gpu_env.py        pemasangan DLL GPU
bahasa.py         teks UI Indonesia / English
donasi.py         dialog donasi
launcher.py       peluncur
build/            resep PyInstaller (.spec), Inno Setup (.iss), skrip build
docs/             BACA.txt, BACA-INI.txt
```

Model (`ckpts/`) dan ffmpeg **tidak disimpan di repo** (ukuran besar). Lihat
`docs/MODEL.md` untuk cara menyiapkannya.

## Build dari sumber

Ringkas — detail angka ada di `docs/BUILD.md`:

```
py -3.14 -m venv .build
.build\Scripts\pip install numpy pyinstaller onnxruntime-gpu sv-ttk
.build\Scripts\pyinstaller --noconfirm build\DVRMagicPortable.spec
# salin folder ffmpeg ke dist\DVRMagic\ffmpeg (wajib)
python build\build_installer.py
```

## Donasi

Aplikasi ini gratis. Donasi sukarela lewat tautan di menu Tentang (Saweria / PayPal).

Made by [@masteguhaja](https://www.youtube.com/@masteguhaja).

## Lisensi

MIT — lihat `LICENSE`.
