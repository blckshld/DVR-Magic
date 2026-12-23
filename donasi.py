"""QRIS donasi untuk DVR Magic.

Modul kecil tanpa dependensi jaringan:
  - crc16 / baca-tulis payload EMV QRIS (TLV)
  - sisipkan nominal (tag 54) -> QRIS dinamis
  - render PNG QR
  - decode gambar QRIS (screenshot/stiker bank) jadi payload teks

CLI:
  donasi.py decode  <gambar.png|jpg>          # ambil payload dari QRIS bank
  donasi.py render  <payload|qris.txt> --amount 25000 -o qr.png
  donasi.py selftest                          # uji CRC + round-trip encode/decode

Payload mentah taruh di qris.txt (satu baris) sebelah exe.
"""
import sys

# ---------------------------------------------------------------- CRC16 CCITT
def crc16(data: bytes) -> str:
    """CRC-16/CCITT-FALSE, dipakai QRIS di tag 63."""
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return "%04X" % crc


def crc_check(ok: bool):
    if not ok:
        raise ValueError("CRC payload QRIS tidak cocok")


# ---------------------------------------------------------------- TLV
def parse(payload: str):
    """Payload tanpa tag 63 -> list (tag, value), urut."""
    out, i = [], 0
    while i < len(payload):
        tag, ln = payload[i:i + 2], payload[i + 2:i + 4]
        if len(tag) < 2 or len(ln) < 2 or not ln.isdigit():
            raise ValueError("TLV rusak di offset %d: %r" % (i, payload[i:i + 8]))
        n = int(ln)
        if tag == "63":
            break
        out.append((tag, payload[i + 4:i + 4 + n]))
        i += 4 + n
    return out


def build(items, dynamic=False) -> str:
    body = ""
    for tag, val in items:
        if tag == "63":
            continue
        if tag == "01":
            val = "12" if dynamic else "11"
        body += "%s%02d%s" % (tag, len(val), val)
    body += "6304"
    return body + crc16(body.encode("ascii"))


def verify(payload: str) -> bool:
    if len(payload) < 8 or "6304" not in payload:
        return False
    head, crc = payload[:-4], payload[-4:]
    return crc16(head.encode("ascii")).upper() == crc.upper()


def info(payload: str) -> dict:
    d = {"valid_crc": verify(payload)}
    for tag, val in parse(payload):
        d[tag] = val
        if tag in ("26", "51"):
            for st, sv in parse(val + "6304" + "0000") if False else _sub(val):
                d["%s.%s" % (tag, st)] = sv
    d["merchant"] = d.get("59", "")
    d["kota"] = d.get("60", "")
    d["nominal"] = d.get("54", "")
    return d


def _sub(val: str):
    out, i = [], 0
    while i + 4 <= len(val):
        tag, ln = val[i:i + 2], val[i + 2:i + 4]
        if not ln.isdigit():
            break
        n = int(ln)
        out.append((tag, val[i + 4:i + 4 + n]))
        i += 4 + n
    return out


def with_amount(payload: str, amount: int) -> str:
    """Payload statis -> dinamis dengan nominal tetap (tag 54)."""
    crc_check(verify(payload))
    items = [(t, v) for t, v in parse(payload) if t != "54"]
    amt = "%d" % int(amount)
    out, done = [], False
    for t, v in items:
        out.append((t, v))
        if t == "53":
            out.append(("54", amt))
            done = True
    if not done:  # tak ada tag currency, taruh sebelum 58
        out, done = [], False
        for t, v in items:
            if t == "58" and not done:
                out.append(("54", amt))
                done = True
            out.append((t, v))
    if not done:
        out.append(("54", amt))
    return build(out, dynamic=True)


# ---------------------------------------------------------------- render / decode
def render(payload: str, path: str, box: int = 10, border: int = 2):
    import qrcode
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M,
                       box_size=box, border=border)
    qr.add_data(payload)
    qr.make(fit=True)
    qr.make_image(fill_color="black", back_color="white").save(path)
    return path


def decode(image_path: str) -> str:
    import zxingcpp
    from PIL import Image
    res = zxingcpp.read_barcodes(Image.open(image_path))
    for r in res:
        if r.text and "6304" in r.text:
            return r.text
    raise ValueError("Tidak ada payload QRIS di gambar itu")


# ---------------------------------------------------------------- GUI hook
def donasi_window(root, payload: str, app_name: str = "DVR Magic"):
    """Toplevel tkinter: pilih nominal -> QR tampil. Pakai di footer app."""
    import io
    import os
    import tempfile
    import tkinter as tk
    from tkinter import ttk

    top = tk.Toplevel(root)
    top.title("Donasi - %s" % app_name)
    top.resizable(False, False)

    tk.Label(top, text="Dukung %s" % app_name, font=("Segoe UI", 13, "bold")).pack(pady=(12, 2))
    tk.Label(top, text="Scan pakai m-banking / e-wallet apa pun (QRIS).\nNominal terisi otomatis.",
             justify="center").pack(pady=(0, 8))

    lbl = tk.Label(top, text="", bg="white", relief="flat")
    lbl.pack(padx=16)

    var = tk.StringVar(value="25000")
    row = ttk.Frame(top)
    row.pack(pady=8)
    for n in ("10000", "25000", "50000", "100000"):
        ttk.Button(row, text="Rp%s" % f"{int(n):,}".replace(",", "."),
                   command=lambda n=n: (var.set(n), _redraw())).pack(side="left", padx=2)
    ent = ttk.Entry(row, textvariable=var, width=10)
    ent.pack(side="left", padx=(8, 2))
    ttk.Button(row, text="Ulang", command=_redraw).pack(side="left")

    note = tk.Label(top, text="", fg="#555")
    note.pack(pady=(0, 12))

    def _redraw():
        raw = var.get().strip().replace(".", "").replace(",", "")
        try:
            amt = int(raw)
        except ValueError:
            note.config(text="Nominal harus angka")
            return
        try:
            p = with_amount(payload, amt) if amt > 0 else payload
        except Exception as e:
            note.config(text="Payload QRIS bermasalah: %s" % e)
            return
        f = os.path.join(tempfile.gettempdir(), "dvr_magic_qris.png")
        render(p, f, box=6)
        img = tk.PhotoImage(file=f)
        lbl.config(image=img)
        lbl.image = img
        note.config(text="a.n. %s - donasi sukarela, bukan pembelian" % info(payload)["merchant"])

    _redraw()
    top.transient(root)
    return top


# ---------------------------------------------------------------- self test
def _demo_payload() -> str:
    """Payload contoh (bukan QRIS nyata) untuk uji struktur."""
    items = [
        ("00", "01"),
        ("01", "11"),
        ("26", "0016ID.CO.QRIS.WWW" "01" "15" "936000990000001"),
        ("52", "5499"),
        ("53", "360"),
        ("58", "ID"),
        ("59", "DVR MAGIC"),
        ("60", "KAB TANGERANG"),
        ("61", "15510"),
        ("62", "07" "08" "DONASI01"),
    ]
    return build(items)


def selftest():
    assert crc16(b"123456789") == "29B1", crc16(b"123456789")  # vektor standar
    p = _demo_payload()
    assert verify(p), "CRC payload demo salah"
    print("[OK] CRC16 vektor 123456789 = 29B1")
    print("[OK] payload demo valid, %d char" % len(p))
    d = with_amount(p, 25000)
    assert verify(d)
    i = info(d)
    assert i["54"] == "25000" and i["01"] == "12", i
    assert i["merchant"] == "DVR MAGIC", i
    print("[OK] with_amount(25000) -> tag 54=%s, tag 01=%s" % (i["54"], i["01"]))
    import tempfile, os
    f = os.path.join(tempfile.gettempdir(), "qris_selftest.png")
    render(d, f)
    back = decode(f)
    assert back == d, "round-trip beda:\n%s\n%s" % (back, d)
    print("[OK] render+decode round-trip identik (%d byte PNG)" % os.path.getsize(f))
    print("[OK] file:", f)
    print("\npayload dinamis:\n" + d)


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd = argv[1]
    if cmd == "selftest":
        selftest()
        return 0
    if cmd == "decode":
        p = decode(argv[2])
        print("PAYLOAD:", p)
        for k, v in sorted(info(p).items()):
            print("  %s = %s" % (k, v))
        return 0
    if cmd == "render":
        src = argv[2]
        payload = open(src).read().strip() if src.lower().endswith((".txt", ".qris")) else src
        amount, out = 0, "qr.png"
        a = argv[3:]
        for i, x in enumerate(a):
            if x == "--amount":
                amount = int(a[i + 1].replace(".", ""))
            elif x in ("-o", "--out"):
                out = a[i + 1]
        p = with_amount(payload, amount) if amount else payload
        render(p, out)
        assert decode(out) == p, "hasil render tidak terbaca balik"
        print("OK tulis %s, nominal %s, merchant %s" % (out, amount or "-", info(payload)["merchant"]))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
