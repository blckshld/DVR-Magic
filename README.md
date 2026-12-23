# DVR Magic

**English** | [Bahasa Indonesia](README.id.md)

A restoration tool for DVR and FPV goggle recordings on Windows: denoise, repair broken
frames, upscale, all the way to 60 fps frame generation. Everything runs locally on your
PC — no data leaves the machine.

Built for analog footage that is blurry, streaky, full of dropouts, or shaky.

## Download the installer

- Windows 10 1903+ / Windows 11, 64-bit.
- [Latest release](https://github.com/blckshld/DVR-Magic/releases/latest) — `DVRMagic-Setup-<version>.exe`.
- NVIDIA GPU: once the app is installed, it offers a **Download & Install CUDA Pack** button
  (~1.2 GB, one time, pulled from the `cuda-pack-v1` release host) — it downloads, verifies
  SHA-256, and installs automatically. To do it manually, grab the
  [CUDA Pack](https://github.com/blckshld/DVR-Magic/releases/tag/cuda-pack-v1) and pick the zip
  via the "Already have a .zip file? Choose it here…" button.
- AMD / Intel GPUs: no pack needed — DirectML support ships inside the installer since 1.1.9.

## Features

- **Broken frame / dropout detection & repair** — scans frames and fills holes with RIFE.
- **Denoise** — `hqdn3d` (fast) or `atadenoise` (smooth, default in other modes).
- **Deinterlace** — `bwdif` for interlaced recordings.
- **Upscale** — RealESRGAN x2 (ONNX) when the model is present, otherwise lanczos.
- **Frame generation** — RIFE 4.7 (ONNX) for 60 fps and to patch missing frames.
- **Stabilizer** — `vidstab` (Stabilized preset).
- **Streak / color-speckle cleanup** — fixes banding and sparkle in the sky.
- **GPU encode** — `h264_nvenc` / CUDA decode when available, CPU fallback.
- **Bilingual UI** — Indonesian / English.
- **CLI** — scriptable from batch files or custom tooling.

## Four modes (presets)

| UI mode (ID / EN) | CLI | What it does |
|---|---|---|
| Cepat / Fast | `--preset cepat` | light denoise, native fps |
| Seimbang / Balanced | `--preset seimbang` | `atadenoise`, upscale to 720p, light sharpening |
| Maksimal / Ultra | `--preset maksimal` | atadenoise, 960p, RIFE 60 fps, SR, streak/sparkle |
| Stabil / Ultra Stabilized | `--preset stabil` | Ultra + camera stabilizer |

## CLI usage

```bat
DVRMagic.exe --cli "D:\footage\ANALOG_0002.MP4" --preset maksimal -o "D:\output.mp4"
```

Full argument list:

```
--cli                     run without the GUI
--preset {cepat,seimbang,maksimal,stabil}     default: maksimal
--enc auto|gpu|cpu        encoder (default auto)
--hwdec auto|off          hardware decoding (default auto)
--pipe auto|yuv420p|rgb24 frame path to ffmpeg
--rife-at auto|target|source
--cas-at post|pre         CAS sharpening position
--repair / --no-sr / --no-streak / --no-sparkle / --stab
--cut <value>             shot detection threshold (default 0.38)
--experimental-osd        OSD remover (experimental)
--lang id|en
-o <output.mp4>
```

## Requirements

- Windows 10/11 x64.
- An NVIDIA GPU (CUDA + NVENC) is strongly recommended. Without one it still runs on CPU, just much slower.
- End users **do not need Python** when using the installer (`DVRMagic-Setup-*.exe`).

## Repository layout

```
win_run.py        main app (GUI + CLI + pipeline)
dvr_core.py       core: frame scan, ffmpeg filter graph, audio
gpu_rife.py       RIFE frame generation via onnxruntime
rife_arch.py      RIFE architecture (for ONNX export)
sr.py             RealESRGAN super-resolution (ONNX)
enhance.py        streak repair & color-speckle cleanup
osd.py            OSD remover (experimental)
chroma_fix.py     chroma correction
cuda_pack.py      CUDA/cuDNN DLL pack
gpu_env.py        GPU DLL installation
bahasa.py         Indonesian / English UI strings
donasi.py         donation dialog
launcher.py       launcher
build/            PyInstaller recipe (.spec), Inno Setup (.iss), build scripts
docs/             BACA.txt, BACA-INI.txt, BUILD.md, MODEL.md
```

Models (`ckpts/`) and ffmpeg are **not stored in this repo** (too large). See
`docs/MODEL.md` for how to set them up.

## Build from source

Short version — exact numbers live in `docs/BUILD.md`:

```
py -3.14 -m venv .build
.build\Scripts\pip install numpy pyinstaller onnxruntime-gpu sv-ttk
.build\Scripts\pyinstaller --noconfirm build\DVRMagicPortable.spec
# copy the ffmpeg folder into dist\DVRMagic\ffmpeg (required)
python build\build_installer.py
```

## Donations

This app is free. Optional donations via the links in the About menu (Saweria / PayPal).

Made by [@masteguhaja](https://www.youtube.com/@masteguhaja).

## License

MIT — see `LICENSE`.
