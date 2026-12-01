"""Segel set uji v11 (12 Nov 2026): 100 pesan "kenapa" ALAMI untuk mengukur CAKUPAN fakta tulisan Claude.

KENAPA ADA
----------
v30: fakta yang ditulis UNTUK pesan uji menaikkan nyambung 12 -> 34%, tapi pesan tanpa fakta tak ikut naik. Pertanyaan berikutnya:
seberapa banyak pertanyaan "kenapa" yang wajar ditanyakan orang ikut tercakup oleh ~1.500 fakta umum? Supaya cakupan tidak bisa
disesuaikan dgn ujian, pesan uji diambil dari generator LAIN (kolam Colab tanya_pengetahuan 30 Sep, 2.241 "kenapa/mengapa", tak
pernah ikut pretraining/SFT k4) dan disegel SEBELUM fakta baru ditulis. Skrip ini TIDAK mencetak isinya; jangan dibuka sampai
lembar v31 dibuat.

Saringan: diawali kenapa/mengapa, 4-16 kata, satu kalimat tanya, unik (huruf kecil), tak berbagi >= 3 kata isi dgn pesan uji
v6-v10 (supaya tak tumpang-tindih dgn set lama). Acak seed 3111.
Keluaran: data/uji_bicara/pesan_v11.txt (100 baris), hanya jumlah yang dicetak.
"""
import glob
import io
import json
import os
import random
import re
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
from buat_sft_alice import isi

DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
UJI = os.path.join(DATA, "uji_bicara")
KELUAR = os.path.join(UJI, "pesan_v11.txt")

if os.path.exists(KELUAR):
    sys.exit("pesan_v11.txt sudah ada -- segel tidak ditimpa")
lama = []
for s in ("6", "7", "8", "9", "10"):
    lama += [set(isi(l)) for l in io.open(os.path.join(UJI, "pesan_v%s.txt" % s), encoding="utf-8") if l.strip()]
kolam, lihat = [], set()
for f in sorted(glob.glob(os.path.join(DATA, "colab_sft", "sft_p0*_sft.jsonl"))):
    for b in io.open(f, encoding="utf-8"):
        d = json.loads(b)
        if d["kategori"] != "tanya_pengetahuan":
            continue
        for q, _ in d["pasangan"]:
            q = " ".join(q.split())
            k = q.lower().strip(" ?!.")
            if not re.match(r"(?i)(kenapa|mengapa)\b", q) or k in lihat:
                continue
            if not (4 <= len(q.split()) <= 16) or q.count("?") != 1 or not q.endswith("?"):
                continue
            if any(len(set(isi(q)) & s) >= 3 for s in lama):
                continue
            lihat.add(k)
            kolam.append(q)
pilih = random.Random(3111).sample(kolam, 100)
with io.open(KELUAR, "w", encoding="utf-8", newline="\n") as o:
    o.writelines(p + "\n" for p in pilih)
print("kolam lolos saring: %d | disegel 100 -> %s (isi tidak dicetak)" % (len(kolam), KELUAR))
