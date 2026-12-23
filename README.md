# DVR Magic

Restore and clean up analog FPV DVR / goggles footage on Windows — reduce noise, fix dropped frames, deinterlace, stabilize, upscale, and smooth playback up to 60 fps. 100% local processing on your PC; nothing is uploaded anywhere.

Made for blurry, noisy, interlaced, or shaky analog DVR recordings.

[Bahasa Indonesia ↓](#bahasa-indonesia)

---

## Download & Install

* OS: Windows 10 (1903+) or Windows 11, 64-bit.
* Installer: Grab DVRMagic-Setup-<version>.exe from the [Latest Release](https://github.com/blckshld/DVR-Magic/releases/latest).
* NVIDIA GPU: After installing, you can enable optional NVIDIA GPU acceleration (~1.2 GB, one-time download) directly inside the app — complete with progress bar, automatic file verification, and a cancel button. Prefer offline/manual setup? [Download the standalone GPU pack](https://github.com/blckshld/DVR-Magic/releases/tag/cuda-pack-v1) and select the .zip file inside the app.
* AMD / Intel GPU: Ready out of the box — no extra download required.
* CPU fallback: Works without a supported GPU, though processing will be significantly slower.

## Key Features

* Dropped-frame repair: Detects damaged or missing frames and reconstructs them smoothly.
* Noise & interference cleanup: Reduces grain, streaking, color speckles, and interlacing artifacts.
* Upscaling & sharpening: Enhances resolution (720p / 960p) for cleaner playback on modern screens.
* 60 fps smoothing: Optional frame interpolation for fluid motion.
* Stabilization: Smooths out shaky flight footage.
* Hardware acceleration: Supports NVIDIA, AMD, and Intel GPUs with automatic CPU fallback.
* Bilingual UI: Switch between English and Bahasa Indonesia.
* CLI mode: Automate batch processing from scripts or terminals.

## Presets

| Preset (EN / ID) | CLI Flag | What It Does |
| :--- | :--- | :--- |
| Fast / Cepat | --preset cepat | Light cleanup, original frame rate |
| Balanced / Seimbang | --preset seimbang | Smoother denoising, 720p upscale, light sharpening |
| Ultra / Maksimal | --preset maksimal | Full cleanup, 960p upscale, 60 fps smoothing, streak/sparkle fix |
| Ultra Stabilized / Stabil | --preset stabil | Ultra preset + camera stabilization |

---

<h2 id="bahasa-indonesia">Bahasa Indonesia</h2>

Pembersih dan pemulih rekaman DVR / goggles FPV analog untuk Windows — kurangi noise, perbaiki frame rusak/hilang, hilangkan garis interlaced, stabilkan gambar, upscale, dan haluskan hingga 60 fps. 100% diproses lokal di PC Anda — tidak ada data yang dikirim ke internet.

Dibuat khusus untuk rekaman DVR analog yang buram, berisik, bergaris, ada dropout, atau goyang.

### Unduh & Pasang

* OS: Windows 10 (1903+) atau Windows 11, 64-bit.
* Installer: Unduh DVRMagic-Setup-<versi>.exe dari [Rilis Terbaru](https://github.com/blckshld/DVR-Magic/releases/latest).
* GPU NVIDIA: Setelah terpasang, akselerasi GPU NVIDIA (~1,2 GB, unduh sekali) bisa langsung dipasang dari dalam aplikasi lengkap dengan progres, verifikasi otomatis, dan tombol batal. Ingin pasang manual/offline? [Unduh paket GPU terpisah](https://github.com/blckshld/DVR-Magic/releases/tag/cuda-pack-v1) lalu pilih file .zip dari dalam aplikasi.
* GPU AMD / Intel: Langsung siap pakai dari installer — tanpa unduhan tambahan.
* Tanpa GPU khusus: Tetap bisa jalan di CPU, tetapi prosesnya jauh lebih lambat.

### Fitur Utama
* Perbaikan frame rusak/dropout: Mendeteksi frame bermasalah dan menambalnya secara halus.
* Pembersih noise & gangguan: Mengurangi bintik, garis streak, butir warna, dan efek interlaced.
* Upscale & penajam gambar: Meningkatkan resolusi (720p / 960p) agar lebih nyaman ditonton.
* Penghalus 60 fps: Pembuatan frame tambahan agar pergerakan lebih mulus.
* Stabilizer: Mengurangi guncangan rekaman.
* Akselerasi GPU: Mendukung GPU NVIDIA, AMD, dan Intel (otomatis turun ke CPU bila tidak tersedia).
* Dua bahasa: Antarmuka tersedia dalam Bahasa Indonesia dan English.
* Mode CLI: Bisa diotomasi lewat skrip atau terminal.

### Mode (Preset)

| Mode (ID / EN) | Flag CLI | Ringkasan |
| :--- | :--- | :--- |
| Cepat / Fast | --preset cepat | Pembersihan ringan, fps asli |
| Seimbang / Balanced | --preset seimbang | Denoise lebih halus, upscale 720p, penajam ringan |
| Maksimal / Ultra | --preset maksimal | Pembersihan penuh, upscale 960p, 60 fps, koreksi streak/sparkle |
| Stabil / Ultra Stabilized | --preset stabil | Mode Maksimal + stabilisasi kamera |

---

<details>
<summary><b>CLI Usage, Architecture & Build from Source (For Advanced Users / Developers)</b></summary>

### CLI Usage

~~~bash
DVRMagic.exe --cli "D:\rekaman\ANALOG_0002.MP4" --preset maksimal -o "D:\keluaran.mp4"
~~~

~~~text
--cli                                      run without GUI
--preset {cepat,seimbang,maksimal,stabil}  default: maksimal
--enc auto|gpu|cpu                         video encoder (default: auto)
--hwdec auto|off                           hardware decoding (default: auto)
--pipe auto|yuv420p|rgb24                  frame pipeline to ffmpeg
--rife-at auto|target|source               frame interpolation stage
--cas-at post|pre                          CAS sharpening placement
--repair / --no-sr / --no-streak / --no-sparkle / --stab
--cut <value>                              shot detection threshold (default: 0.38)
--experimental-osd                         experimental OSD cleanup
--lang id|en                               interface language
-o <output.mp4>                            output path
~~~

### Project Structure

~~~text
win_run.py      main app (GUI + CLI + pipeline)
dvr_core.py     core scanning, ffmpeg filter graph, audio
gpu_rife.py     RIFE 4.7 frame generation (ONNX Runtime)
rife_arch.py    RIFE architecture (for ONNX export)
sr.py           RealESRGAN x2 super-resolution (ONNX Runtime, lanczos fallback)
enhance.py      streak & color sparkle cleanup
osd.py          experimental OSD cleanup
chroma_fix.py   chroma correction
cuda_pack.py    optional NVIDIA GPU runtime pack installer
gpu_env.py      GPU runtime environment setup
bahasa.py       Indonesian / English UI strings
donasi.py       donation dialog
launcher.py     app launcher
nowin.py        hides console windows for child processes (ffmpeg, ffprobe, python)
build/          PyInstaller (.spec), Inno Setup (.iss), build scripts
docs/           user guides & developer docs (BACA.txt, BACA-INI.txt, MODEL.md, BUILD.md)
~~~

Note: Large models (ckpts/) and ffmpeg binaries are not stored in the repository. See docs/MODEL.md for setup details. End users installing DVRMagic-Setup-*.exe do not need Python.

### Build from Source

See docs/BUILD.md for full details:

~~~bash
py -3.14 -m venv .build
.build\Scripts\pip install numpy pyinstaller onnxruntime-gpu sv-ttk
.build\Scripts\pyinstaller --noconfirm build\DVRMagicPortable.spec
# copy ffmpeg folder into dist\DVRMagic\ffmpeg (required)
python build\build_installer.py
~~~

</details>

---

## Support & Donate / Donasi

This app is free. Voluntary support links (Saweria / PayPal) are available inside the app's About / Tentang menu.

## License / Lisensi

MIT License — see [LICENSE](LICENSE).
Built by [@masteguhaja](https://github.com/masteguhaja).
