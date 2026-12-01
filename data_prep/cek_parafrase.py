"""Pemeriksa PARAFRASE TAMBAHAN fakta (15 Nov 2026, rancangan v33: keragaman parafrase dgn dosis tetap).

Berkas data/fakta_claude/parafrase/*.tsv, baris: <berkas fakta>\t<label>\t<q1|q2|...>. Cek:
  - fakta ada (berkas + label), jumlah parafrase per fakta;
  - kembar di dalam fakta, kembar dgn pertanyaan lama fakta itu, kembar lintas fakta;
  - KEBOCORAN UJI (dibuang otomatis waktu membangun data, di sini dilaporkan): Jaccard kata isi >= AMBANG dgn pesan v10 (semua
    100), v11 (100), dan pertanyaan DEV fakta mana pun. AMBANG 0,5 lebih ketat dari 0,6 lama karena penulis pernah melihat v10.
Jawaban benar menjawab tiap pertanyaan TIDAK bisa dicek otomatis -> cek tangan sampel.
Pakai: python data_prep/cek_parafrase.py [berkas.tsv ...]   (tanpa argumen = semua di folder parafrase)
"""
import collections
import glob
import io
import json
import os
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(DIR, ".."))
sys.path.insert(0, DIR)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from buat_sft_alice import isi

AMBANG = 0.5
DF = os.path.join("data", "fakta_claude")


def jac(a, b):
    a, b = set(isi(a)), set(isi(b))
    return len(a & b) / max(1, len(a | b))


def baca_fakta():
    out = {}
    for f in sorted(glob.glob(os.path.join(DF, "fakta_*.tsv"))):
        for b in io.open(f, encoding="utf-8"):
            if b.strip():
                k, j, t = b.rstrip("\n").split("\t")
                out[(os.path.basename(f), k)] = {"jawab": j, "tanya": t.split("|")}
    return out


def baca_parafrase(berkas):
    out = []
    for f in berkas:
        for n, b in enumerate(io.open(f, encoding="utf-8")):
            if b.strip():
                bf, k, qs = b.rstrip("\n").split("\t")
                out.append((os.path.basename(f), n + 1, bf, k, [q.strip() for q in qs.split("|")]))
    return out


def norm(t):
    return " ".join(t.lower().strip(" ?!.").split())


def main(berkas):
    fakta = baca_fakta()
    para = baca_parafrase(berkas)
    v10 = [l.strip() for l in io.open("data/uji_bicara/pesan_v10.txt", encoding="utf-8") if l.strip()]
    v11 = [l.strip() for l in io.open("data/uji_bicara/pesan_v11.txt", encoding="utf-8") if l.strip()]
    dev = [d["tanya"] for d in json.load(io.open(os.path.join(DF, "dev_pt.json"), encoding="utf-8"))]
    lama = collections.Counter(norm(q) for f in fakta.values() for q in f["tanya"])
    baru = collections.Counter(norm(q) for _, _, _, _, qs in para for q in qs)
    n_q, masalah = 0, collections.Counter()
    for sb, n, bf, k, qs in para:
        if (bf, k) not in fakta:
            print("  [%s:%d] FAKTA TAK ADA: %s / %s" % (sb, n, bf, k)); masalah["fakta tak ada"] += 1; continue
        if len(qs) < 8:
            print("  [%s:%d] %s: cuma %d parafrase" % (sb, n, k, len(qs))); masalah["< 8 parafrase"] += 1
        sendiri = {norm(q) for q in fakta[(bf, k)]["tanya"]}
        for q in qs:
            n_q += 1
            if not q or "\t" in q:
                masalah["kosong/tab"] += 1; print("  [%s:%d] %s: kosong/tab" % (sb, n, k))
            if norm(q) in sendiri:
                masalah["sama dgn pertanyaan lama"] += 1
            elif lama[norm(q)] or baru[norm(q)] > 1:
                masalah["kembar lintas fakta"] += 1; print("  [%s:%d] %s: KEMBAR %s" % (sb, n, k, q))
            for nama, kol in (("v10", v10), ("v11", v11), ("dev", dev)):
                m = max(kol, key=lambda v: jac(q, v))
                if jac(q, m) >= AMBANG:
                    masalah["bocor " + nama] += 1
                    print("  [%s:%d] %s: MIRIP %s %.2f  %s  <->  %s" % (sb, n, k, nama, jac(q, m), q, m))
    print("\n%d fakta, %d parafrase baru (rata %.1f/fakta). Masalah: %s" % (
        len(para), n_q, n_q / max(1, len(para)), dict(masalah) or "tidak ada"))


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(glob.glob(os.path.join(DF, "parafrase", "*.tsv"))))
