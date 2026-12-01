"""DPO LANGKAH 3-4 -- label gabungan murni A+C -> pasangan preferensi (23 Nov 2026).

DITETAPKAN SEBELUM LABEL ADA (juga di HASIL_EKSPERIMEN.md "DPO: DATA & UJI")
--------------------------------
Masukan: data/dpo/juri_dpo_label.tsv (C = Sahabat-AI 9B, rubrik klasifikasi v2 tervalidasi) atas butir siapkan_dpo_calon.py.
LABEL AKHIR per butir:
  C bilang P/K/G/R  -> label itu dipakai langsung (presisi bukan-L C tervalidasi 88,2%)
  C bilang L        -> dinilai ulang SATU juri panel A (subagen, prompt klasifikasi v2 = Langkah 0); label A dipakai
  C tak terbaca "?" -> butir dibuang
  Lembar A: butir C-L diacak (seed 1503), <= 260 butir per lembar, tiap lembar = subagen berbeda, id acak.
PASANGAN: per pesan, menang = label akhir L, kalah = label akhir P/K/G/R; semua kombinasi, maksimal 6 per pesan (diundi
  seed 1504). Pesan tanpa L atau tanpa bukan-L tak menyumbang pasangan.
CEK USER: 10 butir acak label akhir (seed 1505) -- lembar cek_dpo_user.tsv; >= 4 beda -> label dicurigai, DPO ditunda.

Pakai: python data_prep/siapkan_dpo_pasangan.py lembar <folder_juri> [--putaran 2]
       python data_prep/siapkan_dpo_pasangan.py gabung <folder_juri> [--putaran 2]
  Putaran 2: folder data/dpo2, label C juri_dpo2_label.tsv, lembar juri A dpo2_a_b<N>.tsv (aturan & seed identik).
"""
import collections
import io
import json
import os
import random
import sys

OUT = os.path.join("data", "dpo")
NAMA = "dpo"
PER_LEMBAR = 260
MAKS_PASANGAN = 6


def label_c():
    kunci = json.load(io.open(os.path.join(OUT, "kunci_juri_dpo.json"), encoding="utf-8"))
    lab = {}
    for l in io.open(os.path.join(OUT, "juri_%s_label.tsv" % NAMA), encoding="utf-8"):
        x = l.rstrip("\n").split("\t")
        if len(x) >= 2 and x[0].strip().isdigit():
            lab[x[0].strip()] = x[1].strip().upper()[:1]
    hilang = [k for k in kunci if k not in lab]
    assert not hilang, "label C belum lengkap: %d butir hilang" % len(hilang)
    return kunci, lab


def lembar(folder):
    kunci, lab = label_c()
    ps = json.load(io.open(os.path.join(OUT, "calon_dpo.json"), encoding="utf-8"))["pesan"]
    c_l = sorted(k for k in kunci if lab[k] == "L")
    r = random.Random(1503)
    r.shuffle(c_l)
    kode = r.sample(range(10000, 99999), len(c_l))
    os.makedirs(folder, exist_ok=True)
    peta, n_lembar = {}, (len(c_l) + PER_LEMBAR - 1) // PER_LEMBAR
    for b in range(n_lembar):
        with io.open(os.path.join(folder, "%s_a_b%d.tsv" % (NAMA, b + 1)), "w", encoding="utf-8", newline="\n") as f:
            f.write("id\tpesan\tbalasan\n")
            for k in range(b * PER_LEMBAR, min(len(c_l), (b + 1) * PER_LEMBAR)):
                i, teks = kunci[c_l[k]]
                f.write("%d\t%s\t%s\n" % (kode[k], ps[i], teks))
                peta["%d|%d" % (b + 1, kode[k])] = c_l[k]
    json.dump(peta, io.open(os.path.join(OUT, "kunci_juri_a.json"), "w"))
    n = collections.Counter(lab.values())
    print("label C: %s | butir C-L %d -> %d lembar juri A di %s" % (dict(n), len(c_l), n_lembar, folder))


def gabung(folder):
    kunci, lab = label_c()
    peta = json.load(io.open(os.path.join(OUT, "kunci_juri_a.json")))
    a = {}
    for b in sorted({int(x.split("|")[0]) for x in peta}):
        for l in io.open(os.path.join(folder, "%s_a_b%d_hasil.tsv" % (NAMA, b)), encoding="utf-8-sig").read().split("\n")[1:]:
            x = l.strip().split("\t")
            if len(x) >= 2 and x[0].strip().isdigit():
                a[peta["%d|%s" % (b, x[0].strip())]] = x[1].strip().upper()[:1]
    assert len(a) == len(peta), "hasil juri A belum lengkap: %d dari %d" % (len(a), len(peta))
    akhir = {}
    for k in kunci:
        if lab[k] == "L":
            akhir[k] = a[k]
        elif lab[k] in "PKGR":
            akhir[k] = lab[k]
    akhir = {k: v for k, v in akhir.items() if v in "LPKGR"}
    ps = json.load(io.open(os.path.join(OUT, "calon_dpo.json"), encoding="utf-8"))["pesan"]
    per = collections.defaultdict(lambda: ([], []))
    for k, v in akhir.items():
        i, teks = kunci[k]
        per[i][0 if v == "L" else 1].append(teks)
    r = random.Random(1504)
    rows, n_pesan = [], 0
    for i in sorted(per):
        w, l = sorted(per[i][0]), sorted(per[i][1])
        kombo = [(x, y) for x in w for y in l]
        if not kombo:
            continue
        n_pesan += 1
        for x, y in (r.sample(kombo, MAKS_PASANGAN) if len(kombo) > MAKS_PASANGAN else kombo):
            rows.append({"pesan": ps[i], "menang": x, "kalah": y})
    with io.open(os.path.join(OUT, "pasangan_dpo.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    cek = sorted(random.Random(1505).sample(sorted(akhir), 10))
    with io.open(os.path.join(OUT, "cek_dpo_user.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("no\tpesan\tbalasan\tlabel(L/P/K/G/R)\n")
        for n, k in enumerate(cek):
            i, teks = kunci[k]
            f.write("%d\t%s\t%s\t\n" % (n, ps[i], teks))
    json.dump({"cek": cek, "label_akhir": {k: akhir[k] for k in cek}},
              io.open(os.path.join(OUT, "cek_dpo_kunci_JANGAN_DIBUKA.json"), "w"))
    na = collections.Counter(a.values())
    nf = collections.Counter(akhir.values())
    print("juri A atas C-L: %s (C-L dikonfirmasi L %.1f%%)" % (dict(na), 100 * na["L"] / max(1, len(a))))
    print("label akhir: %s | L per butir %.1f%%" % (dict(nf), 100 * nf["L"] / len(akhir)))
    print("pesan dgn >= 1 L: %d / %d | pesan penyumbang pasangan %d | pasangan %d -> %s" % (
        sum(1 for i in per if per[i][0]), len(ps), n_pesan, len(rows), os.path.join(OUT, "pasangan_dpo.jsonl")))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 2 and a[-2] == "--putaran" and a[-1] in ("2", "3", "4"):
        OUT, NAMA, a = os.path.join("data", "dpo" + a[-1]), "dpo" + a[-1], a[:-2]
    if len(a) == 2 and a[0] in ("lembar", "gabung"):
        {"lembar": lembar, "gabung": gabung}[a[0]](a[1])
    else:
        print(__doc__)
