# Model dan ffmpeg (tidak di repo)

Repo ini hanya berisi kode. Dua hal besar harus disiapkan sendiri sebelum build/run:

## 1. ffmpeg

Unduh build Windows (GPL) dari https://www.gyan.dev/ffmpeg/builds/ atau
https://github.com/BtbN/FFmpeg-Builds, lalu taruh di:

```
D:\dvr-magic\ffmpeg\bin\ffmpeg.exe
D:\dvr-magic\ffmpeg\bin\ffprobe.exe
```

Setelah PyInstaller selesai, folder `ffmpeg` **wajib** disalin ke
`dist\DVRMagic\ffmpeg` sebelum menjalankan build installer.

## 2. ckpts (model ONNX)

Letakkan di `D:\dvr-magic\app\ckpts\`. Yang dipakai runtime:

| File | Ukuran | Fungsi |
|---|---|---|
| `rife49_fp16_f32gs_sh.onnx` | 10,8 MB | RIFE 4.7 default (non-NHWC) |
| `rife49_nhwc_720x480_f32gs_sh.onnx` | 10,8 MB | RIFE NHWC untuk 720x480 |
| `rife49_nhwc_1080x720_f32gs_sh.onnx` | 10,8 MB | RIFE NHWC untuk 1080x720 |
| `rife49_nhwc_1440x960_f32gs_sh.onnx` | 10,8 MB | RIFE NHWC untuk 1440x960 |
| `rife49_nhwc_1280x960_f32gs_sh.onnx` | 20,6 MB | RIFE NHWC untuk 1280x960 |
| `rife49_opset17.onnx` | 21,4 MB | cadangan opset 17 |
| `RealESRGAN_x2plus_fp16.onnx` | 33,8 MB | super-resolution x2 (fp16) |
| `x4v3_fuse_640x240_to_1280x960_fp16.onnx` | 2,4 MB | SR fuse 640x240 → 1280x960 |
| `x4v3_fuse_720x480_to_1280x960_fp16.onnx` | 2,4 MB | SR fuse 720x480 → 1280x960 |
| `x4v3_fuse_720x480_to_960x720_fp16.onnx` | 2,4 MB | SR fuse 720x480 → 960x720 |

File lain di folder dev (`.full`, `.slim`, `.dedup`, `rife49.pth`,
`rife49_u8_1440x960.onnx`, `RealESRGAN_x2plus.onnx` fp32, `rife49_fp16.onnx` dll.)
tidak dibundel — lihat
`EXCLUDE_CKPTS` di `build/DVRMagicPortable.spec`.

### Dapat dari mana?

- RIFE 4.7: repo resmi https://github.com/hzwer/Practical-RIFE (lisensi MIT), bobot
  `rife49.pth`. Model ONNX di repo ini diekspor sendiri dengan `rife_arch.py`.
- RealESRGAN: https://github.com/xinntao/Real-ESRGAN (lisensi BSD-3-Clause).

Resep ekspor ONNX ada di `rife_arch.py` + skrip `export_onnx*.py` (di repo dev).
