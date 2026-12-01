"""Korpus pretraining DIALOG dari hasil Colab (Sahabat-AI 9B, 100.000 percakapan, 27-28 Sep).

KENAPA ADA
----------
Generator dialog (uji_pretrain_t64_e4) hanya punya ~5,2 jt token unik = ~4 token/parameter,
jauh di bawah 20 yang dianjurkan. Uji skala data 5 Sep (subtitle) TIDAK menjawab pertanyaan ini
karena datanya berantakan. Dialog Colab lolos pilot buta: nyambung 96%, wajar 100% (lebih
nyambung dari XPersona ~76-80%). Keragaman setara korpus lama (distinct-2 per 1 jt kata
0,285 lawan 0,258).

FORMAT: sama dengan pretrain_dialog.txt -- CRLF, satu giliran per baris, blok dipisah baris
kosong. Satu blok = satu PERCAKAPAN utuh (bukan pasangan lepas), jadi tiap baris adalah
balasan untuk baris sebelumnya -- bentuk yang sama dengan pasangan di korpus lama, hanya
lebih panjang.

KEBOCORAN: percakapan yang memuat giliran SAMA PERSIS (dinormalkan) dengan ucapan dev/ujian
XPersona dibuang SELURUHNYA (bukan hanya barisnya -- membuang satu baris merusak urutan
balasan). Uji bicara mengambil pesannya dari dev, jadi ini wajib nol.

Pakai: python data_prep/buat_pretrain_colab.py
"""
import glob
import io
import json
import os
import random

from buat_pretrain_besar import DATA, DEV, UJI, norm, ucapan

SUMBER = sorted(glob.glob(os.path.join(DATA, "colab_produksi", "prod_p*_dialog.jsonl")))
KELUAR = os.path.join(DATA, "pretrain_colab.txt")
KELUAR_GABUNG = os.path.join(DATA, "pretrain_dialog_colab.txt")   # lama + colab
# Tahap 2 (2 Okt 2026): `python buat_pretrain_colab.py tahap2` memakai SEMUA potongan (p01-p20, 200.000 percakapan)
# dan menulis ke berkas BARU (*2.txt). Tanpa argumen = perilaku lama persis (hanya p01-p10), supaya berkas yang
# dipakai eksperimen terdahulu (dan cache .tok-nya) tidak berubah.
import sys as _sys
# Tahap 3 (5 Okt 2026): `tahap3` = p01-p27 -> *3.txt. `tahap2` DIKUNCI ke p01-p20 (dulu memakai semua potongan
# yang ada -- begitu p21-p27 datang, tahap2 akan diam-diam berubah isinya).
# Tahap 4 (13 Okt 2026): `tahap4` = p01-p36 -> *4.txt; pesan uji v7 ikut disaring.
# Tahap 5 (15 Okt 2026): `tahap5` = p01-p60 (p37+ = topik_tahap5 + topik_tahap4, generator kv-fp8) -> *5.txt.
TAHAP5 = _sys.argv[1:] == ["tahap5"]
TAHAP4 = _sys.argv[1:] == ["tahap4"] or TAHAP5
TAHAP3 = _sys.argv[1:] == ["tahap3"] or TAHAP4
TAHAP2 = _sys.argv[1:] == ["tahap2"] or TAHAP3
_BATAS = 60 if TAHAP5 else 36 if TAHAP4 else 27 if TAHAP3 else 20 if TAHAP2 else 10
SUMBER = [f for f in SUMBER if int(os.path.basename(f)[6:8]) <= _BATAS]
if TAHAP5:
    KELUAR = os.path.join(DATA, "pretrain_colab5.txt")
    KELUAR_GABUNG = os.path.join(DATA, "pretrain_dialog_colab5.txt")
elif TAHAP4:
    KELUAR = os.path.join(DATA, "pretrain_colab4.txt")
    KELUAR_GABUNG = os.path.join(DATA, "pretrain_dialog_colab4.txt")
elif TAHAP3:
    KELUAR = os.path.join(DATA, "pretrain_colab3.txt")
    KELUAR_GABUNG = os.path.join(DATA, "pretrain_dialog_colab3.txt")
elif TAHAP2:
    KELUAR = os.path.join(DATA, "pretrain_colab2.txt")
    KELUAR_GABUNG = os.path.join(DATA, "pretrain_dialog_colab2.txt")
LAMA = os.path.join(DATA, "pretrain_dialog.txt")
CRLF = "\r\n"


def main():
    terlarang = ucapan(UJI) | ucapan(DEV)
    if TAHAP2:
        # Tahap 2 bertopik kehidupan pribadi -- domain pesan uji bicara v5. 3 pesan v5 ditemukan PERSIS sebagai
        # giliran di data baru, jadi pesan v5 diperlakukan sama dengan ucapan dev/ujian XPersona: percakapan yang
        # memuatnya dibuang utuh. (Tahap 1 tanpa saringan ini: 0 kecocokan persis.)
        uji = ["pesan_v5.txt"] + (["pesan_v6.txt"] if TAHAP3 else []) + (["pesan_v7.txt"] if TAHAP4 else [])   # v6 utama sejak 3 Okt
        terlarang |= {norm(l.strip()) for u in uji for l in io.open(os.path.join(DATA, "uji_bicara", u), encoding="utf-8")
                      if l.strip()}
    percakapan = []
    for f in SUMBER:
        percakapan += [json.loads(l)["giliran"] for l in io.open(f, encoding="utf-8")]
    print("sumber: %d berkas, %d percakapan" % (len(SUMBER), len(percakapan)))

    simpan, bocor = [], 0
    for c in percakapan:
        c = [" ".join(t.split()) for t in c]
        if any(norm(t) in terlarang for t in c):
            bocor += 1
            continue
        simpan.append(c)
    print("dibuang karena memuat ucapan dev/ujian: %d (%.2f%%) | disimpan %d"
          % (bocor, 100.0 * bocor / len(percakapan), len(simpan)))

    random.Random(2809).shuffle(simpan)    # potongan berurutan -> acak, supaya tak ada blok per-benih
    teks = CRLF.join(CRLF.join(c) + CRLF for c in simpan)
    io.open(KELUAR, "w", encoding="utf-8", newline="").write(teks)
    lama = io.open(LAMA, encoding="utf-8", newline="").read()
    if not lama.endswith(CRLF + CRLF):
        lama = lama.rstrip(CRLF) + CRLF + CRLF
    io.open(KELUAR_GABUNG, "w", encoding="utf-8", newline="").write(lama + teks)
    mb = lambda p: os.path.getsize(p) / 1e6
    print("-> %s (%.1f MB)" % (KELUAR, mb(KELUAR)))
    print("-> %s (%.1f MB = lama %.1f + colab)" % (KELUAR_GABUNG, mb(KELUAR_GABUNG), mb(LAMA)))


if __name__ == "__main__":
    main()
