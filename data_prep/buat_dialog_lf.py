"""Korpus dialog berakhiran LF + sampel acak untuk melatih vocab dialog (audit 28-29 Sep).

KENAPA ADA
----------
Audit program 28 Sep: `vocab_cerita.bpe` (TinyStories, LF) dipakai di korpus dialog CRLF ->
2,99 byte/token, 25% vocab mati/langka, `\r`+`\n` = 12,7% token latih, kata santai terpecah
(g, ng, ak). Perbaikan: vocab baru DILATIH DI DIALOG, dan baris baru dinormalkan ke LF
(CRLF memboroskan satu token per baris tanpa informasi apa pun).

Sampel vocab diambil ACAK per blok dari seluruh korpus, bukan awalan berkas -- awalan
`pretrain_dialog_colab.txt` isinya dialog LAMA semua (18,7 MB pertama), jadi vocab dari awalan
akan salah domain lagi.

Keluaran:
    data/pretrain_dialog_colab_lf.txt   korpus latih (isi identik, CRLF -> LF)
    data/pretrain_dialog_val_lf.txt     validasi (isi identik, CRLF -> LF)
    data/sampel_vocab_dialog.txt        ~10 MB blok acak, untuk latih_vocab.exe

Pakai: python data_prep/buat_dialog_lf.py
"""
import io
import os
import random

DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
BYTE_SAMPEL = 10_000_000


def ke_lf(src, dst):
    t = io.open(src, encoding="utf-8", newline="").read()
    n_cr = t.count("\r")
    t = t.replace("\r\n", "\n")
    assert "\r" not in t, "ada \\r lepas (bukan bagian CRLF) di %s" % src
    io.open(dst, "w", encoding="utf-8", newline="").write(t)
    print("%s -> %s | %d CRLF dinormalkan | %.1f MB" % (os.path.basename(src), os.path.basename(dst),
                                                         n_cr, len(t.encode("utf-8")) / 1e6))
    return t


def main():
    latih = ke_lf(os.path.join(DATA, "pretrain_dialog_colab.txt"), os.path.join(DATA, "pretrain_dialog_colab_lf.txt"))
    ke_lf(os.path.join(DATA, "pretrain_dialog_val.txt"), os.path.join(DATA, "pretrain_dialog_val_lf.txt"))

    blok = [b for b in latih.split("\n\n") if b.strip()]
    random.Random(2909).shuffle(blok)
    ambil, n = [], 0
    for b in blok:
        if n >= BYTE_SAMPEL:
            break
        ambil.append(b)
        n += len(b.encode("utf-8")) + 2
    io.open(os.path.join(DATA, "sampel_vocab_dialog.txt"), "w", encoding="utf-8", newline="").write(
        "\n\n".join(ambil) + "\n\n")
    print("sampel vocab: %d blok acak dari %d (%.1f MB)" % (len(ambil), len(blok), n / 1e6))


if __name__ == "__main__":
    main()
