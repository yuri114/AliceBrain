"""Saring pasangan SFT yang PESAN-nya mirip pesan uji bicara v5 (2 Okt 2026).

Korpus tahap 2 bertopik kehidupan pribadi (domain pesan v5). Penjaga yang sama dengan data Alice
(data_prep/buat_sft_alice.py: Jaccard kata isi >= 0,5 ATAU kemiripan huruf string kata isi >= 0,75; diuji
100/100 pesan v5 tertangkap, parafrase dekat tertangkap, beda isi lolos) diterapkan ke pesan tiap pasangan.
Paralel per proses (multiprocessing) karena 1,6 jt pasangan x 100 pesan v5.

Pakai: python data_prep/saring_sft_v5.py data/sft_k2_train.tsv data/sft_k2_train_bersih.tsv
"""
import io
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import buat_sft_alice as s  # noqa: E402

V5 = None
# 5 Okt 2026: argumen ke-3 opsional = berkas pesan uji lain yang ikut dijaga (mis. data/uji_bicara/pesan_v6.txt).
UJI_TAMBAHAN = sys.argv[3:]


def _init():
    global V5
    V5 = [(s.kata(l), s.huruf(l)) for f in [s.V5] + UJI_TAMBAHAN
          for l in io.open(f, encoding="utf-8") if l.strip()]


def _cek(baris):
    return not s.mirip_v5(baris.split("\t", 1)[0], V5)


def main():
    masuk, keluar = sys.argv[1], sys.argv[2]
    baris = [l for l in io.open(masuk, encoding="utf-8") if l.strip()]
    with Pool(max(1, (os.cpu_count() or 4) - 2), initializer=_init) as p:
        lolos = p.map(_cek, baris, chunksize=5000)
    simpan = [b for b, ok in zip(baris, lolos) if ok]
    with io.open(keluar, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(simpan)
    print("%s: %d pasangan -> %d (dibuang mirip v5: %d, %.2f%%)" % (
        masuk, len(baris), len(simpan), len(baris) - len(simpan), 100.0 * (len(baris) - len(simpan)) / len(baris)))


if __name__ == "__main__":
    main()
