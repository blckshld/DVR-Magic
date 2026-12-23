"""Dua bahasa untuk DVR Magic — satu kamus terpusat.

STRINGS["id"] dan STRINGS["en"] memuat SEMUA teks yang terlihat. Tidak ada
string UI yang boleh ditulis langsung di win_run.py, supaya ganti bahasa bisa
memperbarui layar tanpa restart.

Bahasa terakhir disimpan di %LOCALAPPDATA%\\DVRMagic\\config.json.
"""
import json
import locale
import os
import sys

NAMA_BAHASA = {"id": "Indonesia", "en": "English"}

STRINGS = {
    "id": {
        # --- layar utama ---
        "judul": "DVR Magic",
        "input_label": "File DVR:",
        "browse": "Pilih File…",
        "output_prefix": "Hasil: ",
        "output_empty": "Hasil: —",
        "preset_box": "Pilih Mode Render",
        "p_stabil": "Ultra Stabilized — 960p, 60 fps + Stabilisasi (Paling Berat)",
        "p_maksimal": "Ultra — 960p, 60 fps, Tanpa Stabilisasi",
        "p_seimbang": "Balanced — Naik ke 720p (FPS Asli)",
        "p_cepat": "Fast — Bersihkan Noise Ringan (FPS Asli)",
        "d_cepat": "Membersihkan noise dan garis halus tanpa menaikkan resolusi maupun FPS. "
                   "Paling cepat dan tetap bisa berjalan tanpa GPU.",
        "d_seimbang": "Meningkatkan ketajaman ke 720p dengan FPS asli tanpa frame sisipan. "
                      "Cocok untuk rekaman yang sudah 60 fps dan terasa lebih ringan dari Ultra.",
        "d_maksimal": "Resolusi naik ke 960p, gerakan diperhalus ke 60 fps, dan frame yang "
                      "hilang ikut dipulihkan. Pilihan terbaik jika rekaman sudah cukup stabil.",
        "d_stabil": "Hasil setajam Ultra ditambah peredam guncangan kamera. Pas untuk rekaman "
                    "yang goyang; tepi gambar sedikit ter-crop dan prosesnya sekitar dua kali "
                    "lebih lama.",
        "rife_note": "Catatan: Tahap RIFE 4.9 memakai GPU — NVIDIA lewat CUDA, AMD/Intel lewat "
                     "DirectML — untuk membuat frame sisipan hingga 60 fps dan memulihkan "
                     "frame yang hilang. Tanpa GPU yang didukung, tahap ini dilewati dan "
                     "FPS mengikuti rekaman asli.",
        "start": "Mulai Render",
        "stop": "Berhenti",
        # --- status ---
        "st_ready": "Siap",
        "st_work": "Memproses: %s%%",
        "st_cancel": "Dibatalkan",
        "st_done": "Selesai",
        "st_fail": "Gagal",
        "st_stopping": "Menghentikan proses…",
        # --- log ---
        "log_input": "Input   : ",
        "log_output": "Output  : ",
        "log_mode": "Mode    : ",
        "log_scan": "Memindai rekaman…",
        "log_stopping": "Menghentikan proses…",
        "log_stopped": "Dihentikan oleh pengguna.",
        "log_result": "Hasil   : ",
        "log_failed": "GAGAL: ",
        # --- footer ---
        "donate": "Dukung Aplikasi",
        "about": "Tentang",
        "language": "Bahasa: Indonesia",
        "gpu_none": "GPU tidak terdeteksi",
        "cpu_none": "CPU tidak terdeteksi",
        # --- Tentang ---
        "about_title": "Tentang DVR Magic",
        "about_tagline": "Membersihkan rekaman DVR atau goggles FPV yang buram, bergaris, dan "
                         "penuh noise agar kembali nyaman ditonton.",
        "about_sub": "Panduan Memilih Mode",
        "about_cepat": "Untuk rekaman yang sudah cukup bagus dan hanya perlu dibersihkan ringan. "
                       "Paling cepat, resolusi dan FPS tetap, serta bisa berjalan tanpa GPU.",
        "about_seimbang": "Untuk rekaman 60 fps yang kurang tajam. Naik ke 720p dengan FPS asli "
                          "tanpa tambahan frame buatan, sehingga gerakan tetap alami.",
        "about_maksimal": "Hasil paling tajam untuk kamera yang stabil. Naik ke 960p, diperhalus "
                          "ke 60 fps, dan frame yang hilang ikut dipulihkan — lebih cepat "
                          "daripada Ultra Stabilized.",
        "about_stabil": "Sama seperti Ultra ditambah peredam guncangan kamera. Cocok untuk rekaman "
                        "yang banyak bergetar (handheld, motor, atau FPV agresif). Tepi gambar "
                        "sedikit ter-crop dan prosesnya sekitar dua kali lebih lama.",
        "about_rife": "RIFE 4.9 bekerja dengan memperkirakan gerakan di antara dua frame lalu "
                      "menyisipkan frame baru untuk mencapai 60 fps dan memulihkan frame yang "
                      "hilang. Tanpa GPU yang didukung (NVIDIA CUDA atau AMD/Intel DirectML), tahap ini dilewati otomatis.",
        "about_credit": "Dibuat oleh @masteguhaja — gratis digunakan, donasi sukarela.",
        "follow_me": "Follow me",
        "pv_working_busy": "Membuat preview",
        "about_support": "Dukung melalui:",
        "lk_saweria": "Saweria (Indonesia)",
        "lk_paypal": "PayPal (Luar Negeri)",
        "about_other": "Cek juga proyek lain: tourkarimunjawa.com",
        "don_bca_title": "Transfer Bank (BCA)",
        "don_bca_no": "6930264839",
        "don_bca_name": "Teguh Samodra G",
        "don_bca_holder": "Atas Nama",
        "don_bca_copy": "Salin Nomor",
        "don_bca_copied": "Nomor tersalin",
        "don_intl_note": "",
        "about_close": "Tutup",
        # --- donasi ---
        "don_title": "Dukung DVR Magic",
        "don_intro": "Aplikasi ini gratis. Kalau merasa terbantu, donasi sukarela bisa lewat "
                     "salah satu jalur di bawah. Terima kasih.",
        "don_id": "Indonesia (QRIS, e-wallet)",
        "don_id_qris": "Indonesia (QRIS)",
        "don_intl": "Luar negeri (PayPal)",
        "don_card": "PayPal menerima kartu kredit/debit tanpa akun PayPal.",
        "don_later": "Nanti saja",
        # --- pesan ---
        "warn_input_t": "Belum ada input",
        "warn_input_m": "Pilih rekaman DVR dulu.",
        "warn_gpu_t": "Butuh GPU",
        "warn_gpu_m": "Mode ini butuh GPU untuk membuat frame tambahan.\n"
                      "Pilih Balanced atau Fast.",
        "no_gpu_warn": "GPU tidak terdeteksi (frame generation: %s, encoder: %s). "
                       "Mode Ultra dinonaktifkan; render berjalan di CPU.",
        "done_title": "Selesai",
        "done_msg": "Hasil:\n",
        "fail_title": "Render gagal",
        "pick_title": "Pilih rekaman DVR",
        "pick_filter": "Rekaman DVR",
        "pick_all": "Semua file",
        "drop_more": "File lain diabaikan",
        # --- Preview 5 detik ---
        "pv_button": "Preview 5 Detik",
        "pv_start_at": "Mulai di:",
        "pv_need_file": "Pilih file DVR dulu untuk membuat preview.",
        "pv_working": "Membuat preview…",
        "pv_failed": "Preview gagal",
        "pv_label_before": "ASLI",
        "pv_label_after": "HASIL",
        "pv_too_short": "Klip terlalu pendek untuk preview.",
        "pv_ready": "Preview dibuka di pemutar video.",

        # --- log pipeline (dari win_run.pipeline) ---
        "lg_frames": "  %d frame, %d rusak (%d rentetan)",
        "lg_broken": "  rusak: ",
        "lg_grade": "  noise=%s motion=%s head_switch=%s baris",
        "lg_grade_fail": "  analisa cepat gagal (%s), pakai nilai default",
        "lg_level_fail": "  ukur level gagal (%s), pakai grade tetap",
        "lg_level_narrow": "  level: rentang sempit (%.0f-%.0f), grade ringan",
        "lg_level": "  level: p2 %.0f -> %.0f, p98 %.0f -> %.0f (%d frame sampel)",
        "lg_repair": "Memperbaiki frame rusak secara temporal…",
        "lg_osd_detect": "Mendeteksi OSD (eksperimental)…",
        "lg_osd_found": "  OSD %.2f%% layar, %d bagian",
        "lg_osd_fail": "  OSD gagal: ",
        "lg_stab_map": "Stabilizer: memetakan gerakan kamera (lolos 1)…",
        "lg_stab_done": "Stabilizer: gerakan dipetakan untuk %d frame",
        "lg_stab_fail": "Stabilizer gagal (%s), lanjut tanpa stabilizer",
        "lg_enc_direct": "Tanpa frame generation, encode langsung…",
        "lg_enc_done": "Selesai dalam %.0f s (tanpa RIFE)",
        "lg_decode_gpu": "Decode GPU: %s",
        "lg_decode_sw": "Decode: software",
        "lg_sr": "Super-resolution: %s (%s)",
        "lg_fg_src": "Frame generation: sumber %dx%d -> SR x2 -> %dx%d",
        "lg_fg_target": "Frame generation di resolusi target (%dx%d)",
        "lg_fg_source": "Frame generation di resolusi sumber (%dx%d)",
        "lg_streak": "Perbaikan streak: aktif (temporal median 3 frame)",
        "lg_grain": "Pembersih butir warna: aktif (temporal median 3 frame)",
        "lg_rife_done": "RIFE: %d frame masuk, %d keluar, %d digenerate ulang, %d scene cut, %.1f fps",
        "lg_mux": "Menyatukan audio…",
        "lg_done": "Selesai dalam %.0f s",
        "lg_output": "Keluaran: %dx%d @ %g fps, encoder %s",
        "lg_rife_split": "RIFE infer: %.1f fps (%d frame sisipan) | total: %.1f fps | %s%s",
        "lg_fused_geom": "Geometri model fusi: %dx%d -> %dx%d (4:3, SAR dikoreksi)",
        "lg_chroma": "chroma_fix: aktif level %d, rata-rata %.2f%% piksel plane chroma (U/V) diperbaiki per frame (%d frame)",
        # --- CUDA / GPU jujur ---
        "cuda_warn_t": "GPU tidak dipakai",
        "cuda_warn_missing": "PC ini punya GPU NVIDIA (%s), tetapi DLL CUDA belum lengkap. "
                             "Tanpa itu render berjalan di CPU dan bisa 50-70 kali lebih lambat.",
        "cuda_warn_failed": "PC ini punya GPU NVIDIA (%s), tetapi CUDA gagal diaktifkan:\n%s\n"
                            "Render akan berjalan di CPU dan sangat lambat.",
        "cuda_warn_nogpu": "Tidak ada GPU yang didukung terdeteksi (%s). Aplikasi akan berjalan di "
                           "CPU. Mode Ultra butuh GPU NVIDIA (CUDA) atau AMD/Intel (DirectML).",
        "cuda_install_btn": "Pasang CUDA Pack…",
        "cuda_install_title": "Pilih DVRMagic-CUDA-Pack.zip",
        "cuda_install_ok": "CUDA Pack terpasang di:\n%s\n\nTutup dan buka lagi aplikasi "
                           "supaya GPU aktif.",
        "cuda_install_fail": "CUDA Pack gagal dipasang",
        "cuda_zip_filter": "CUDA Pack",
        "cuda_restart_hint": "Muat ulang aplikasi untuk mengaktifkan GPU.",
        "cuda_dl_btn": "Unduh & Pasang CUDA Pack (~1,2 GB)",
        "cuda_dl_btn_run": "Mengunduh… (klik untuk batal)",
        "cuda_file_btn": "Sudah punya file .zip? Pilih di sini…",
        "cuda_dl_mulai": "Menyiapkan unduhan CUDA Pack…",
        "cuda_dl_progress": "Mengunduh CUDA Pack… %d%% (%s / %s MB)",
        "cuda_dl_bytes": "Mengunduh CUDA Pack… %s MB",
        "cuda_dl_batal": "Unduhan CUDA Pack dibatalkan.",
        "cuda_dl_fail_warn": "Unduhan CUDA Pack gagal. Coba lagi, atau unduh manual lalu pilih file .zip.",
        "cuda_status_ok": "CUDA aktif",
        "dml_status_ok": "DirectML aktif — GPU AMD/Intel dipakai lewat DirectX",


    },
    "en": {
        "judul": "DVR Magic",
        "input_label": "DVR File:",
        "browse": "Browse…",
        "output_prefix": "Output: ",
        "output_empty": "Output: —",
        "preset_box": "Render Mode",
        "p_stabil": "Ultra Stabilized — 960p, 60 fps + Stabilization (Heaviest)",
        "p_maksimal": "Ultra — 960p, 60 fps, No Stabilization",
        "p_seimbang": "Balanced — 720p Upscale (Native FPS)",
        "p_cepat": "Fast — Light Denoise Only (Native FPS)",
        "d_cepat": "Removes light noise and fine lines without upscaling or changing FPS. "
                   "Fastest option and runs without a GPU.",
        "d_seimbang": "Upscales to 720p at the native frame rate with no interpolated frames. "
                      "Ideal for footage that is already 60 fps and lighter than Ultra.",
        "d_maksimal": "Upscales to 960p, smooths motion to 60 fps, and rebuilds dropped frames. "
                      "Best choice when your footage is already steady.",
        "d_stabil": "Same sharpness as Ultra with added camera stabilization. Best for shaky "
                    "footage; edges are slightly cropped and rendering takes about twice as long.",
        "rife_note": "Note: RIFE 4.9 uses your GPU (NVIDIA CUDA, or AMD/Intel via DirectML) to generate in-between frames "
                     "up to 60 fps and rebuild dropped frames. Without a supported GPU, this "
                     "stage is skipped and the original FPS is kept.",
        "start": "Start Render",
        "stop": "Stop",
        "st_ready": "Ready",
        "st_work": "Processing: %s%%",
        "st_cancel": "Canceled",
        "st_done": "Done",
        "st_fail": "Failed",
        "st_stopping": "Stopping process…",
        "log_input": "Input   : ",
        "log_output": "Output  : ",
        "log_mode": "Mode    : ",
        "log_scan": "Scanning footage…",
        "log_stopping": "Stopping process…",
        "log_stopped": "Stopped by user.",
        "log_result": "Result  : ",
        "log_failed": "FAILED: ",
        "donate": "Support App",
        "about": "About",
        "language": "Language: English",
        "gpu_none": "No GPU detected",
        "cpu_none": "CPU not detected",
        "about_title": "About DVR Magic",
        "about_tagline": "Cleans up blurry, noisy, and interlaced DVR or FPV goggles footage so "
                         "it looks crisp and watchable again.",
        "about_sub": "Which Mode Should I Pick?",
        "about_cepat": "Best for footage that already looks decent and just needs light "
                       "cleanup. Fastest option, keeps original resolution and FPS, and works "
                       "without a GPU.",
        "about_seimbang": "Best for 60 fps footage that needs sharper detail. Upscales to 720p "
                          "at native FPS without synthesized frames, keeping motion natural.",
        "about_maksimal": "Sharpest result for steady shots. Upscales to 960p, smooths motion to "
                          "60 fps, and rebuilds dropped frames — faster than Ultra Stabilized.",
        "about_stabil": "Same as Ultra with added camera stabilization. Ideal for shaky handheld, "
                        "motorcycle, or aggressive FPV clips. Edges are slightly cropped and "
                        "processing takes roughly twice as long.",
        "about_rife": "RIFE 4.9 estimates motion between adjacent frames to synthesize new "
                      "in-between frames for 60 fps playback and dropped-frame recovery. "
                      "Without a supported GPU (NVIDIA CUDA or AMD/Intel DirectML), this step is skipped automatically.",
        "about_credit": "Created by @masteguhaja — free to use, voluntary donations welcome.",
        "follow_me": "Follow me",
        "pv_working_busy": "Building preview",
        "about_support": "Support via:",
        "lk_saweria": "Saweria (Indonesia)",
        "lk_paypal": "PayPal (International)",
        "about_other": "Also check out another project: tourkarimunjawa.com",
        "don_bca_title": "",
        "don_bca_no": "",
        "don_bca_name": "",
        "don_bca_holder": "",
        "don_bca_copy": "",
        "don_bca_copied": "",
        "don_intl_note": "International donations: link coming soon (Buy Me a Coffee / Ko-fi).",
        "about_close": "Close",
        "don_title": "Support DVR Magic",
        "don_intro": "This app is free. If it helped you, an optional donation through either "
                     "channel below is appreciated. Thank you.",
        "don_id": "Indonesia (QRIS, e-wallet)",
        "don_id_qris": "Indonesia (QRIS)",
        "don_intl": "Outside Indonesia (PayPal)",
        "don_card": "PayPal accepts credit/debit cards without a PayPal account.",
        "don_later": "Maybe later",
        "warn_input_t": "No DVR file",
        "warn_input_m": "Select a DVR recording first.",
        "warn_gpu_t": "GPU required",
        "warn_gpu_m": "This mode needs a GPU for frame generation.\n"
                      "Pick Balanced or Fast instead.",
        "no_gpu_warn": "No GPU detected (frame generation: %s, encoder: %s). "
                       "Ultra modes are disabled; rendering will run on CPU.",
        "done_title": "Completed",
        "done_msg": "Output:\n",
        "fail_title": "Render failed",
        "pick_title": "Select DVR recording",
        "pick_filter": "DVR recordings",
        "pick_all": "All files",
        "drop_more": "Other files ignored",
        "pv_button": "5s Preview",
        "pv_start_at": "Start at:",
        "pv_need_file": "Select a DVR file first to build a preview.",
        "pv_working": "Building preview…",
        "pv_failed": "Preview failed",
        "pv_label_before": "BEFORE",
        "pv_label_after": "AFTER",
        "pv_too_short": "Clip too short for a preview.",
        "pv_ready": "Preview opened in your video player.",

        "lg_frames": "  %d frames, %d corrupted (%d runs)",
        "lg_broken": "  corrupted: ",
        "lg_grade": "  noise=%s motion=%s head_switch=%s lines",
        "lg_grade_fail": "  quick analysis failed (%s), using defaults",
        "lg_level_fail": "  level measurement failed (%s), keeping fixed grade",
        "lg_level_narrow": "  level: narrow range (%.0f-%.0f), light grade",
        "lg_level": "  level: p2 %.0f -> %.0f, p98 %.0f -> %.0f (%d sample frames)",
        "lg_repair": "Repairing corrupted frames temporally…",
        "lg_osd_detect": "Detecting OSD (experimental)…",
        "lg_osd_found": "  OSD %.2f%% of screen, %d parts",
        "lg_osd_fail": "  OSD failed: ",
        "lg_stab_map": "Stabilizer: mapping camera motion (pass 1)…",
        "lg_stab_done": "Stabilizer: motion mapped for %d frames",
        "lg_stab_fail": "Stabilizer failed (%s), continuing without it",
        "lg_enc_direct": "No frame generation, encoding directly…",
        "lg_enc_done": "Finished in %.0f s (no RIFE)",
        "lg_decode_gpu": "GPU decode: %s",
        "lg_decode_sw": "Decode: software",
        "lg_sr": "Super-resolution: %s (%s)",
        "lg_fg_src": "Frame generation: source %dx%d -> SR x2 -> %dx%d",
        "lg_fg_target": "Frame generation at target resolution (%dx%d)",
        "lg_fg_source": "Frame generation at source resolution (%dx%d)",
        "lg_streak": "Streak repair: on (temporal median, 3 frames)",
        "lg_grain": "Color-grain cleaner: on (temporal median, 3 frames)",
        "lg_rife_done": "RIFE: %d frames in, %d out, %d regenerated, %d scene cuts, %.1f fps",
        "lg_mux": "Muxing audio…",
        "lg_done": "Finished in %.0f s",
        "lg_output": "Output: %dx%d @ %g fps, encoder %s",
        "lg_rife_split": "RIFE infer: %.1f fps (%d generated frames) | total: %.1f fps | %s%s",
        "lg_fused_geom": "Fused model geometry: %dx%d -> %dx%d (4:3, SAR corrected)",
        "lg_chroma": "chroma_fix: on level %d, %.2f%% of chroma-plane (U/V) pixels fixed per frame on average (%d frames)",
        "cuda_warn_t": "GPU not in use",
        "cuda_warn_missing": "This PC has an NVIDIA GPU (%s), but the CUDA DLLs are missing. "
                             "Without them rendering runs on CPU and can be 50-70x slower.",
        "cuda_warn_failed": "This PC has an NVIDIA GPU (%s), but CUDA failed to start:\n%s\n"
                            "Rendering will run on CPU and be very slow.",
        "cuda_warn_nogpu": "No supported GPU detected (%s). The app will run on CPU. "
                           "Ultra modes need an NVIDIA (CUDA) or AMD/Intel (DirectML) GPU.",
        "cuda_install_btn": "Install CUDA Pack…",
        "cuda_install_title": "Select DVRMagic-CUDA-Pack.zip",
        "cuda_install_ok": "CUDA Pack installed to:\n%s\n\nClose and reopen the app "
                           "so the GPU can be used.",
        "cuda_install_fail": "CUDA Pack installation failed",
        "cuda_zip_filter": "CUDA Pack",
        "cuda_restart_hint": "Reload the app to enable the GPU.",
        "cuda_dl_btn": "Download & Install CUDA Pack (~1.2 GB)",
        "cuda_dl_btn_run": "Downloading… (click to cancel)",
        "cuda_file_btn": "Already have the .zip? Pick it here…",
        "cuda_dl_mulai": "Preparing CUDA Pack download…",
        "cuda_dl_progress": "Downloading CUDA Pack… %d%% (%s / %s MB)",
        "cuda_dl_bytes": "Downloading CUDA Pack… %s MB",
        "cuda_dl_batal": "CUDA Pack download cancelled.",
        "cuda_dl_fail_warn": "CUDA Pack download failed. Try again, or download it manually and pick the .zip file.",
        "cuda_status_ok": "CUDA active",
        "dml_status_ok": "DirectML active — AMD/Intel GPU used via DirectX",


    },
}

NAMA_MODE = {"cepat": "Fast", "seimbang": "Balanced",
             "maksimal": "Ultra", "stabil": "Ultra Stabilized"}


def _config_path():
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
    folder = os.path.join(base, "DVRMagic") if base else os.path.dirname(
        os.path.abspath(sys.argv[0]))
    try:
        os.makedirs(folder, exist_ok=True)
    except Exception:                                        # noqa: BLE001
        folder = os.path.dirname(os.path.abspath(sys.argv[0]))
    return os.path.join(folder, "config.json")


def _baca():
    try:
        with open(_config_path(), encoding="utf-8") as f:
            return json.load(f)
    except Exception:                                        # noqa: BLE001
        return {}


def simpan(nilai):
    data = _baca()
    data.update(nilai)
    try:
        with open(_config_path(), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return True
    except Exception:                                        # noqa: BLE001
        return False


def _tebak():
    sumber = []
    try:
        sumber.append(locale.getlocale()[0])
    except Exception:                                        # noqa: BLE001
        pass
    if hasattr(locale, "getdefaultlocale"):
        try:
            sumber.append(locale.getdefaultlocale()[0])
        except Exception:                                    # noqa: BLE001
            pass
    for s in sumber:
        if s and str(s).lower().startswith(("id", "in")):
            return "id"
    try:
        import ctypes
        lid = ctypes.windll.kernel32.GetUserDefaultUILanguage()
        if (lid & 0x3FF) == 0x21:            # 0x0421 = Indonesian
            return "id"
    except Exception:                                        # noqa: BLE001
        pass
    return "en"


# Urutan prioritas: DVR_LANG (env, dipakai CLI/worker) -> config -> locale OS.
_aktif = (os.environ.get("DVR_LANG") or "").strip().lower() \
    or _baca().get("bahasa") or _tebak()
if _aktif not in STRINGS:
    _aktif = "en"
os.environ["DVR_LANG"] = _aktif        # diteruskan ke worker/CLI


def bahasa():
    return _aktif


def set_bahasa(kode):
    global _aktif
    if kode in STRINGS:
        _aktif = kode
        os.environ["DVR_LANG"] = kode
        simpan({"bahasa": kode})
        return True
    return False


def lain():
    return "en" if _aktif == "id" else "id"


def t(kunci):
    """Teks untuk kunci ini pada bahasa aktif."""
    kamus = STRINGS.get(_aktif) or STRINGS["en"]
    return kamus.get(kunci) or STRINGS["en"].get(kunci) or kunci


def mode(key):
    """Nama mode yang konsisten di log (Balanced, bukan seimbang)."""
    return NAMA_MODE.get(key, key)
