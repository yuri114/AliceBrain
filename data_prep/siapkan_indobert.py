"""Data latih JURI INDOBERT (26 Nov 2026) -- calon pengganti juri A (Opus) dalam label DPO.

DITETAPKAN SEBELUM HASIL (juga di HASIL_EKSPERIMEN.md "VALIDASI JURI INDOBERT")
--------------------------------
LATIH: semua label juri A Opus atas butir yang C sebut L di DPO1/DPO2/DPO3 (1.673 + 6.831 + 7.347 butir), target biner
  L (1) lawan bukan-L (0). Sumber: data/dpo*/kunci_juri_a.json + data/panel_arsip/<nama>_a_b<N>_hasil.tsv.
  Butir yang pesannya juga ada di set uji DIBUANG (pengaman kebocoran). Teks: pesan [SEP] balasan.
DEV: 10% PESAN (seed 1600) -- hanya pemantauan/early stopping (pilih epoch dgn loss dev terendah), TIDAK menyetel ambang.
UJI: 364 butir validasi juri murah (data/colab_juri/murah.tsv, id = kunci_juri_murah.json). Ambang P(L) >= 0,5 TETAP.
  Dinilai validasi_juri_murah.py (acuan panel Opus, aturan sama: setuju >= 92,1%, presisi L >= 90,7%).
Keluaran: data/colab_indobert/{latih,dev}.jsonl, uji.json

Pakai: python data_prep/siapkan_indobert.py
"""
import collections
import io
import json
import os
import random
import re

OUT = os.path.join("data", "colab_indobert")
ARSIP = os.path.join("data", "panel_arsip")


def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def uji():
    items = []
    for l in io.open(os.path.join("data", "colab_juri", "murah.tsv"), encoding="utf-8").read().split("\n")[1:]:
        x = l.split("\t")
        if len(x) >= 3:
            items.append({"id": int(x[0]), "pesan": x[1], "balasan": x[2]})
    return items


def latih_semua(pesan_uji):
    rows, buang = [], 0
    for nama in ("dpo", "dpo2", "dpo3"):
        d = os.path.join("data", nama)
        kunci = json.load(io.open(os.path.join(d, "kunci_juri_dpo.json"), encoding="utf-8"))
        peta = json.load(io.open(os.path.join(d, "kunci_juri_a.json")))
        ps = json.load(io.open(os.path.join(d, "calon_dpo.json"), encoding="utf-8"))["pesan"]
        lembar = sorted({int(x.split("|")[0]) for x in peta})
        n = 0
        for b in lembar:
            for l in io.open(os.path.join(ARSIP, "%s_a_b%d_hasil.tsv" % (nama, b)), encoding="utf-8-sig").read().split("\n")[1:]:
                x = l.strip().split("\t")
                if len(x) < 2 or not x[0].strip().isdigit():
                    continue
                kc = peta["%d|%s" % (b, x[0].strip())]
                i, teks = kunci[kc]
                lab = x[1].strip().upper()[:1]
                if lab not in "LPKGR":
                    continue
                if norm(ps[i]) in pesan_uji:
                    buang += 1
                    continue
                rows.append({"pesan": ps[i], "balasan": teks, "label": int(lab == "L"), "asal": nama, "lab5": lab})
                n += 1
        assert n + 0 >= len(peta) - 5, (nama, n, len(peta))
        print("  %s: %d butir" % (nama, n))
    return rows, buang


def main():
    os.makedirs(OUT, exist_ok=True)
    u = uji()
    pesan_uji = {norm(x["pesan"]) for x in u}
    rows, buang = latih_semua(pesan_uji)
    pesan = sorted({r["pesan"] for r in rows})
    dev = set(random.Random(1600).sample(pesan, len(pesan) // 10))
    lat = [r for r in rows if r["pesan"] not in dev]
    dv = [r for r in rows if r["pesan"] in dev]
    for nm, rr in (("latih", lat), ("dev", dv)):
        with io.open(os.path.join(OUT, nm + ".jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for r in rr:
                f.write(json.dumps({"pesan": r["pesan"], "balasan": r["balasan"], "label": r["label"]}, ensure_ascii=False) + "\n")
    json.dump(u, io.open(os.path.join(OUT, "uji.json"), "w", encoding="utf-8"), ensure_ascii=False)
    c = collections.Counter(r["lab5"] for r in rows)
    print("butir %d (dibuang krn pesan uji %d) | latih %d / dev %d | L %.1f%% | label5 %s | uji %d" % (
        len(rows), buang, len(lat), len(dv), 100 * sum(r["label"] for r in rows) / len(rows), dict(c), len(u)))


if __name__ == "__main__":
    main()
