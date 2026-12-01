"""Data pilot "kenapa" dari pasangan tanya_pengetahuan yang SUDAH ADA (6 Nov 2026, lanjutan v28).

KENAPA ADA
----------
v28: nyambung MMI hanya 15% pada pesan "kenapa"; data SFT k4 punya kira-kira 400 pasangan pengetahuan dari 2,88 jt. Batch
SFT Alice 30 Sep (data/colab_sft) berisi 8.310 pasangan kategori tanya_pengetahuan yang tidak ikut SFT k4 -- jadi sebab-akibat
"bentuk data" bisa diuji tanpa generasi baru.

PENJAGA UJIAN (lebih ketat dari buat_sft_alice): pesan uji = "kenapa" di v6/v7/v8 + seluruh v9. Pasangan dibuang bila
  (a) pesan ATAU balasan memuat kata isi JARANG dari pesan uji (df di pesan k4 < AMBANG_JARANG), atau
  (b) pesannya berbagi >= 2 kata isi dengan satu pesan uji.
Jadi uji mengukur apakah model belajar BENTUK menjelaskan di topik yang tak pernah dilihat di pilot, bukan hafalan.

Keluaran: data/sft_kenapa_pilot.tsv (pasangan tersaring), data/sft_kenapa_campur.tsv (+ sampel k4 sama banyak, juga tersaring;
1:1 mengikuti campur_sft.py), data/uji_bicara/lembar_mutu_kenapa.tsv (60 acak untuk dicek tangan).
Pakai: python data_prep/buat_sft_kenapa.py
"""
import collections
import glob
import io
import json
import os
import random
import re
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
from buat_sft_alice import MAKS_KATA_BALASAN, isi

DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
UJI = os.path.join(DATA, "uji_bicara")
AMBANG_JARANG = 3000     # ~0,1% dari 2,88 jt pesan
SEED = 3012


def pesan_uji():
    out = []
    for s in "678":
        out += [l.strip() for l in io.open(os.path.join(UJI, "pesan_v%s.txt" % s), encoding="utf-8")
                if re.search(r"\bkenapa\b", l.lower())]
    return out + [l.strip() for l in io.open(os.path.join(UJI, "pesan_v9.txt"), encoding="utf-8") if l.strip()]


def main():
    uji = pesan_uji()
    isi_uji = [set(isi(p)) for p in uji]
    kata_uji = set().union(*isi_uji)
    k4 = [l for l in io.open(os.path.join(DATA, "sft_k4_train.tsv"), encoding="utf-8", errors="replace") if "\t" in l]
    df = collections.Counter()
    for l in k4:
        df.update(set(isi(l.split("\t")[0])) & kata_uji)
    jarang = {w for w in kata_uji if df[w] < AMBANG_JARANG}
    print("%d pesan uji, %d kata isi, %d jarang (df < %d)" % (len(uji), len(kata_uji), len(jarang), AMBANG_JARANG))

    def bocor(p, r):
        ip = set(isi(p))
        # "apung": imbuhan beda lolos dari saringan kata ("gunung es bisa mengapung" lawan uji "es batu bisa ngapung").
        return bool((ip | set(isi(r))) & jarang) or any(len(ip & u) >= 2 for u in isi_uji) or "apung" in (p + r).lower()

    pasangan, dilihat, buang = [], set(), collections.Counter()
    for f in sorted(glob.glob(os.path.join(DATA, "colab_sft", "sft_p*_sft.jsonl"))):
        for b in io.open(f, encoding="utf-8"):
            d = json.loads(b)
            if d["kategori"] != "tanya_pengetahuan":
                continue
            for p, r in d["pasangan"]:
                k = p.lower().strip()
                if k in dilihat:
                    buang["duplikat"] += 1
                elif len(r.split()) > MAKS_KATA_BALASAN or "\t" in p + r:
                    buang["panjang"] += 1
                elif bocor(p, r):
                    buang["topik uji"] += 1
                else:
                    dilihat.add(k)
                    pasangan.append((p, r))
    n_kenapa = sum(1 for p, _ in pasangan if re.search(r"\bkenapa\b", p.lower()))
    print("pasangan tersaring: %d (kenapa %d) | dibuang %s" % (len(pasangan), n_kenapa, dict(buang)))

    rnd = random.Random(SEED)
    sampel = []
    for l in rnd.sample(k4, 3 * len(pasangan)):
        p, r = l.rstrip("\n").split("\t")[:2]
        if not bocor(p, r):
            sampel.append((p, r))
        if len(sampel) == len(pasangan):
            break
    assert len(sampel) == len(pasangan)
    campur = pasangan + sampel
    rnd.shuffle(campur)
    for nama, isi_berkas in (("sft_kenapa_pilot.tsv", pasangan), ("sft_kenapa_campur.tsv", campur)):
        with io.open(os.path.join(DATA, nama), "w", encoding="utf-8", newline="\n") as f:
            f.writelines("%s\t%s\n" % x for x in isi_berkas)
    with io.open(os.path.join(UJI, "lembar_mutu_kenapa.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines("%s\t%s\n" % x for x in rnd.sample([x for x in pasangan if re.search(r"\bkenapa\b", x[0].lower())], 60))
    print("campur: %d pasangan -> data/sft_kenapa_campur.tsv" % len(campur))


if __name__ == "__main__":
    main()
