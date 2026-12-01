"""Data PILOT C: FAKTA DI KONTEKS (17 Nov 2026). Bukan produksi.

Baris IDENTIK data kontrol uji selaras (buat_sft_selaras.susun(): sampel k4 35.798 seed 1611 + pasangan fakta latih v32 x2),
satu-satunya beda: tiap baris diberi KONTEKS = fakta teratas BM25 untuk pesannya bila lolos gerbang (bm25_fakta.AMBANG),
selain itu kosong -- persis yang terjadi saat dipakai. Balasan TIDAK diubah: contoh k4 yang mendapat fakta tak relevan tetap
berbalasan asli (model belajar mengabaikan), contoh fakta mendapat faktanya sendiri (model belajar memakai).
Format TSV 3 kolom konteks<TAB>pesan<TAB>balasan -> buat_sft_konteks.exe ... 128 konteks (prompt = konteks CRLF pesan CRLF).
Pakai: python data_prep/buat_sft_konteks.py
  -> data/sft_konteks_train.tsv, data/audit_heldout/baru_konteks.tsv (held-out `baru` dgn konteks gerbang yang sama)
"""
import io
import os
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(DIR, ".."))
sys.path.insert(0, DIR)
os.chdir(ROOT)
from bm25_fakta import Bm25Fakta
from buat_sft_selaras import susun

KELUAR = os.path.join("data", "sft_konteks_train.tsv")
HELDOUT = os.path.join("data", "audit_heldout", "baru.tsv")
HELDOUT_K = os.path.join("data", "audit_heldout", "baru_konteks.tsv")


def tulis(baris_masuk, path, m, fakta_baris=None):
    n_ctx = n_ctx_k4 = n_k4 = n_f = n_f_sendiri = 0
    with io.open(path, "w", encoding="utf-8", newline="") as o:
        for n, b in enumerate(baris_masuk):
            b = b.rstrip("\r\n")
            pesan, balasan = b.split("\t", 1)
            ctx, j = m.konteks(pesan)
            assert "\t" not in ctx and "\n" not in ctx
            o.write("%s\t%s\t%s\n" % (ctx, pesan, balasan))
            n_ctx += bool(ctx)
            if fakta_baris is not None:
                if n in fakta_baris:
                    n_f += 1
                    n_f_sendiri += (j == fakta_baris[n])
                else:
                    n_k4 += 1
                    n_ctx_k4 += bool(ctx)
    print("%s: %d baris, berkonteks %d (%.1f%%)" % (path, len(baris_masuk), n_ctx, 100.0 * n_ctx / len(baris_masuk)))
    if fakta_baris is not None:
        print("  k4: %d, berkonteks (fakta tak relevan) %d (%.1f%%) | fakta: %d, konteks = faktanya sendiri %d (%.1f%%)" % (
            n_k4, n_ctx_k4, 100.0 * n_ctx_k4 / n_k4, n_f, n_f_sendiri, 100.0 * n_f_sendiri / n_f))


def main():
    m = Bm25Fakta()
    baris, fakta_baris, n_k4, n_f = susun()
    tulis(baris, KELUAR, m, fakta_baris)
    held = [b for b in io.open(HELDOUT, encoding="utf-8", newline="") if "\t" in b]
    tulis(held, HELDOUT_K, m)


if __name__ == "__main__":
    main()
