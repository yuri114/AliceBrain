"""REWARD MODEL GENERATIF RM1 -- data (30 Nov 2026). Pra-registrasi: HASIL_EKSPERIMEN.md "REWARD MODEL GENERATIF (RM1)".

Label AKHIR gabungan murni A+C putaran 1-4 -> baris SFT "<pesan> || <balasan>\t<ya|tidak>".
Pesan putaran 4 diacak seed 1550 -> 1.400 latih / 300 dev / 300 uji; putaran 1-3 seluruhnya latih.
Keluaran: data/rm/{latih,dev,uji}.tsv + .bin (buat_sft) + data/rm/split.json (indeks pesan putaran 4 dev/uji).
Pakai: python data_prep/siapkan_rm.py
"""
import collections
import io
import json
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import siapkan_dpo_pasangan as sp  # noqa: E402

ARSIP = os.path.join("data", "panel_arsip")
OUT = os.path.join("data", "rm")
SEP = " || "


def label_akhir(nama):
    """{(i, teks): label} label akhir A+C satu putaran (identik siapkan_dpo_pasangan.gabung)."""
    sp.OUT, sp.NAMA = os.path.join("data", nama), nama
    kunci, lab = sp.label_c()
    peta = json.load(io.open(os.path.join(sp.OUT, "kunci_juri_a.json")))
    a = {}
    for b in sorted({int(x.split("|")[0]) for x in peta}):
        for l in io.open(os.path.join(ARSIP, "%s_a_b%d_hasil.tsv" % (nama, b)), encoding="utf-8-sig").read().split("\n")[1:]:
            x = l.strip().split("\t")
            if len(x) >= 2 and x[0].strip().isdigit():
                a[peta["%d|%s" % (b, x[0].strip())]] = x[1].strip().upper()[:1]
    assert len(a) == len(peta), (nama, len(a), len(peta))
    out = {}
    for k, (i, teks) in kunci.items():
        v = a[k] if lab[k] == "L" else lab[k]
        if v in "LPKGR":
            out[(i, teks)] = v
    pesan = json.load(io.open(os.path.join(sp.OUT, "calon_dpo.json"), encoding="utf-8"))["pesan"]
    return pesan, out


def baris(p, r, v):
    assert "\t" not in p + r and "\n" not in p + r
    return "%s%s%s\t%s" % (p, SEP, r, "ya" if v == "L" else "tidak")


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = {"latih": [], "dev": [], "uji": []}
    stat = collections.Counter()
    for nama in ("dpo", "dpo2", "dpo3"):
        pesan, lab = label_akhir(nama)
        for (i, r), v in sorted(lab.items()):
            rows["latih"].append(baris(pesan[i], r, v))
            stat["latih_" + ("L" if v == "L" else "bukan")] += 1
    pesan4, lab4 = label_akhir("dpo4")
    idx = list(range(len(pesan4)))
    random.Random(1550).shuffle(idx)
    bagian = {i: "latih" for i in idx[:1400]}
    bagian.update({i: "dev" for i in idx[1400:1700]})
    bagian.update({i: "uji" for i in idx[1700:]})
    for (i, r), v in sorted(lab4.items()):
        rows[bagian[i]].append(baris(pesan4[i], r, v))
        stat[bagian[i] + "_" + ("L" if v == "L" else "bukan")] += 1
    random.Random(1551).shuffle(rows["latih"])
    for nm, rs in rows.items():
        tsv = os.path.join(OUT, nm + ".tsv")
        io.open(tsv, "w", encoding="utf-8", newline="\n").write("\n".join(rs) + "\n")
        r = subprocess.run(["./buat_sft.exe", tsv, "data/vocab_cerita.bpe", tsv[:-4] + ".bin", tsv[:-4] + "_dilewati.txt"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        lewat = len(io.open(tsv[:-4] + "_dilewati.txt").read().split())
        print("%-5s %6d baris | dilewati >65 token %d | %s" % (nm, len(rs), lewat, (r.stdout.strip().splitlines() or [""])[-1]))
    json.dump({"dev": sorted(idx[1400:1700]), "uji": sorted(idx[1700:])}, io.open(os.path.join(OUT, "split.json"), "w"))
    print(dict(stat))


if __name__ == "__main__":
    main()
