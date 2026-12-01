"""Data uji PENYELARASAN PARAFRASE (16 Nov 2026; trainer engine_gpu/latih_sft_selaras_gpu.cu). Bukan produksi.

Rancangan: SFT lanjutan PENDEK dari v32 (sft_rehearsal_pt_d464), dua run dgn data & urutan IDENTIK, beda hanya lambda:
  kontrol  lambda = 0  (jalur latih_sft_gpu persis)
  selaras  lambda > 0  (NT-Xent pada keadaan LN akhir di token terakhir pesan, pasangan = 2 kalimat tanya latih fakta sama)
DATA (satu epoch): pasangan fakta latih PERSIS v32 (pasangan_latih() = logika v32; dev & pesan v10 tak pernah dilatih) x ULANG
ditambah sampel k4 sebanyak PORSI_K4 x baris fakta (seed 1611). ULANG 2 (bukan 8 seperti uji dosis) supaya hafalan tidak
jenuh dan ongkos held-out kecil; yang diuji di sini generalisasi, bukan hafalan.
GRUP: satu baris per fakta = indeks contoh .bin dari kalimat tanya latih BERBEDA (salinan pertama tiap kalimat, sesudah
baris yang dilewati buat_sft.exe dibuang); fakta dgn < 2 kalimat tersisa tak masuk.
Pakai: python data_prep/buat_sft_selaras.py tsv     -> data/sft_selaras_train.tsv
       buat_sft.exe data/sft_selaras_train.tsv data/vocab_cerita.bpe data/sft_selaras_train.bin data/sft_selaras_train_lewat.txt
       python data_prep/buat_sft_selaras.py grup    -> data/sft_selaras_grup.txt
"""
import collections
import io
import os
import random
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(DIR, ".."))
sys.path.insert(0, DIR)
os.chdir(ROOT)
from buat_sft_diag_dosis import pasangan_latih

ULANG = 2
PORSI_K4 = 3
SUMBER = os.path.join("data", "sft_k4_train.tsv")
TSV = os.path.join("data", "sft_selaras_train.tsv")
LEWAT = os.path.join("data", "sft_selaras_train_lewat.txt")
GRUP = os.path.join("data", "sft_selaras_grup.txt")


def susun():
    """Daftar baris tsv berurutan + untuk tiap baris fakta (indeks baris -> fakta i). Deterministik."""
    fakta, latih, dev = pasangan_latih()
    baris_f = [("%s\t%s\n" % (t, a), i) for i, t, a in latih] * ULANG
    k4 = [b for b in io.open(SUMBER, encoding="utf-8", newline="") if "\t" in b]
    sampel = random.Random(1611).sample(k4, int(round(PORSI_K4 * len(baris_f))))
    baris = sampel + [b for b, _ in baris_f]
    fakta_baris = {len(sampel) + n: i for n, (_, i) in enumerate(baris_f)}
    return baris, fakta_baris, len(sampel), len(baris_f)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    baris, fakta_baris, n_k4, n_f = susun()
    if mode == "tsv":
        with io.open(TSV, "w", encoding="utf-8", newline="") as o:
            o.writelines(baris)
        print("k4 %d + fakta %d (x%d) = %d baris -> %s" % (n_k4, n_f, ULANG, len(baris), TSV))
    elif mode == "grup":
        lewat = sorted(int(x) for x in io.open(LEWAT).read().split())
        sl = set(lewat)
        import bisect
        grup = collections.defaultdict(dict)       # fakta -> {kalimat tanya: indeks bin}
        for n, i in fakta_baris.items():
            if n in sl:
                continue
            tanya = baris[n].split("\t", 1)[0]
            grup[i].setdefault(tanya, n - bisect.bisect_left(lewat, n))
        g2 = [sorted(v.values()) for _, v in sorted(grup.items()) if len(v) >= 2]
        with io.open(GRUP, "w", encoding="utf-8", newline="\n") as o:
            for g in g2:
                o.write(" ".join(map(str, g)) + "\n")
        print("grup: %d fakta dgn >= 2 kalimat tanya (rata %.2f kalimat) | baris dilewati buat_sft: %d -> %s" % (
            len(g2), sum(map(len, g2)) / len(g2), len(lewat), GRUP))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
