"""Cek berkas fakta tulisan Claude (12 Nov 2026): format, jumlah, pertanyaan kembar, dan kebocoran ke pesan v10 TAK TERCAKUP.
Tidak membaca pesan_v11 (tersegel). Pakai: python data_prep/cek_fakta_claude.py
"""
import collections
import glob
import io
import json
import os
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
from buat_sft_alice import isi

DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
v10 = [l.strip() for l in io.open(os.path.join(DATA, "uji_bicara", "pesan_v10.txt"), encoding="utf-8") if l.strip()]
belah = json.load(io.open(os.path.join(DATA, "uji_bicara", "pesan_v10_belah.json"), encoding="utf-8"))
df = collections.Counter()
import re
with io.open(os.path.join(DATA, "sft_k4_train.tsv"), encoding="utf-8", errors="replace") as fk:
    for n_, b_ in enumerate(fk):
        if n_ >= 300000:
            break
        df.update(set(re.findall(r"[a-z]+", b_.lower())))
kontrol = [(v10[i], set(isi(v10[i]))) for i in belah["tak_tercakup"]]
tanya = collections.Counter()
total = 0
for f in sorted(glob.glob(os.path.join(DATA, "fakta_claude", "fakta_*.tsv"))):
    n = 0
    for k, b in enumerate(io.open(f, encoding="utf-8")):
        if not b.strip():
            continue
        x = b.rstrip("\n").split("\t")
        if len(x) != 3 or len(x[2].split("|")) < 3 or not x[1].strip():
            print("  RUSAK %s baris %d: %s" % (os.path.basename(f), k + 1, b[:80]))
            continue
        n += 1
        if len(x[1].split()) > 32:
            print("  PANJANG %s [%s] %d kata" % (os.path.basename(f), x[0], len(x[1].split())))
        for t in x[2].split("|"):
            tanya[t.lower().strip(" ?")] += 1
        if "06" <= os.path.basename(f)[6:8]:
            for pk, ik in kontrol:
                for t in [x[1]] + x[2].split("|"):
                    sama = set(isi(t)) & ik
                    jarang = [w for w in sama if df[w] < 3000]
                    if len(jarang) >= 2:
                        print("  BOCOR? %s [%s] %s  <->  %s  %s" % (os.path.basename(f), x[0], t, pk, jarang))
                        break
    total += n
    print("%-32s %4d fakta" % (os.path.basename(f), n))
kembar = [t for t, c in tanya.items() if c > 1]
print("TOTAL %d fakta | pertanyaan kembar lintas fakta: %d %s" % (total, len(kembar), kembar[:15]))
