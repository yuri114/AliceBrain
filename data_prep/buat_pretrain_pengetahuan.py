"""Korpus pretraining k4 + FAKTA tulisan Claude (12 Nov 2026, rancangan V31 di uji_bicara.py).

KENAPA ADA
----------
v30: fakta lewat SFT lanjutan menaikkan "kenapa" tercakup 12 -> 34% tapi merusak held-out +0,10. Di sini fakta masuk ke
PRETRAINING (resep audit identik, jalankan_audit_k4_d464.ps1), tersebar acak di korpus 70 jt token, sehingga dosisnya
datang bersama bahasa umum, bukan didesakkan lewat SFT kecil. SFT sesudahnya = sft_k4_train, TANPA fakta.

RANCANGAN (ditetapkan sebelum training)
  Fakta: data/fakta_claude/fakta_*.tsv (01-05 = 309 fakta v30, 06-16 = fakta baru). Satu pertanyaan per fakta disisihkan
  sbg DEV dgn seed 1317 dan urutan yang SAMA dgn uji_fakta_claude.py (309 fakta pertama dapat dev yang sama). Pertanyaan
  latih dibuang bila Jaccard kata isi >= 0,6 dgn pesan v10 mana pun, atau kembar lintas fakta.
  Tiap pasangan (tanya, jawab) ditulis sbg satu percakapan dua giliran, disisipkan di celah percakapan yang diacak (seed
  3121). Jumlah salinan PER FAKTA = ceil(LIHAT_PER_EPOCH / pasangan latih fakta itu), jadi tiap fakta ~25 lihat per epoch,
  4 epoch = ~100 lihat (dosis uji dosis), walau jumlah parafrasenya beda (3-6 sesudah rapikan_fakta_claude.py).
  pesan_v11 TIDAK dibaca (tersegel).
Keluaran: data/pretrain_dialog_colab4_pengetahuan.txt, data/fakta_claude/dev_pt.json.
Pakai: python data_prep/buat_pretrain_pengetahuan.py
"""
import collections
import io
import json
import os
import random
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(DIR, ".."))
sys.path.insert(0, DIR)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import uji_fakta_claude as ufc
from buat_sft_alice import isi

LIHAT_PER_EPOCH = 25
SUMBER = os.path.join("data", "pretrain_dialog_colab4.txt")
KELUAR = os.path.join("data", "pretrain_dialog_colab4_pengetahuan.txt")
DEV = os.path.join("data", "fakta_claude", "dev_pt.json")


def main():
    fakta = ufc.baca()
    v10 = [l.strip() for l in io.open("data/uji_bicara/pesan_v10.txt", encoding="utf-8") if l.strip()]
    rnd = random.Random(1317)
    seen = collections.Counter(t.lower().strip(" ?") for f in fakta for t in f["tanya"])
    latih, dev, buang = [], [], collections.Counter()
    for i, f in enumerate(fakta):
        j_dev = rnd.randrange(len(f["tanya"]))
        if f["kunci"]:
            dev.append({"i": i, "berkas": f["berkas"], "kunci": f["kunci"], "tanya": f["tanya"][j_dev], "jawab": f["jawab"]})
        for j, t in enumerate(f["tanya"]):
            if j == j_dev:
                continue
            if any(ufc.jaccard(t, v) >= 0.6 for v in v10):
                buang["mirip v10"] += 1
            elif seen[t.lower().strip(" ?")] > 1:
                buang["kembar"] += 1
            else:
                latih.append((i, t.strip(), f["jawab"].strip()))
    per_fakta = collections.Counter(i for i, _, _ in latih)
    salin = {i: -(-LIHAT_PER_EPOCH // n) for i, n in per_fakta.items()}
    print("%d fakta | pasangan latih %d | dev %d | dibuang %s | salinan per pasangan: %s" % (
        len(fakta), len(latih), len(dev), dict(buang), dict(sorted(collections.Counter(salin.values()).items()))))

    teks = io.open(SUMBER, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in teks[:10000] else "\n"
    pemisah = nl + nl
    perc = teks.split(pemisah)
    print("korpus %s: %d percakapan, akhir baris %r" % (SUMBER, len(perc), nl))
    blok = [q + nl + a for i, q, a in latih for _ in range(salin[i])]
    r = random.Random(3121)
    sisip = collections.defaultdict(list)
    for b in blok:
        sisip[r.randrange(len(perc))].append(b)
    with io.open(KELUAR, "w", encoding="utf-8", newline="") as o:
        for k, p in enumerate(perc):
            if k:
                o.write(pemisah)
            o.write(p)
            for b in sisip.get(k, ()):
                o.write(pemisah + b)
    json.dump(dev, io.open(DEV, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    kata_f = sum(len(b.split()) for b in blok)
    kata_k = len(teks.split())
    print("disisipkan %d blok fakta (%d pasangan) = %d kata, %.2f%% dari %d kata korpus; rata %.1f lihat/fakta/epoch" % (
        len(blok), len(latih), kata_f, 100.0 * kata_f / kata_k, kata_k, len(blok) / len(per_fakta)))
    print("-> %s | dev -> %s" % (KELUAR, DEV))


if __name__ == "__main__":
    main()
