"""UJI BICARA v35 (17 Nov 2026) -- GERBANG FAKTA YANG TIDAK MENEMBAK OBROLAN BIASA. Tanpa training.

LATAR. v34 (uji_bicara_konteks.py): sistem S (gerbang BM25 lolos -> kalimat fakta dibacakan, selain itu v32+MMI) lawan v32+MMI di
300 pesan: nyambung 49 -> 58%, wajar 14 -> 29,7% (p=2e-10). Cacatnya: gerbang lolos di 18% obrolan biasa, nyambung kontrol
79 -> 71% (0:8, p=0,0078). Ide perbaikan LAHIR dari melihat kontrol v34, jadi diuji di SET BARU: 200 pesan v6-v8 yang TIDAK dipakai
v34 (79 berisi "kenapa", 121 obrolan biasa; gerbang lama lolos di 31 obrolan biasa -- angka ini dihitung saat menyusun pilihan,
tanpa membangkitkan atau melihat balasan apa pun di set ini).

LENGAN (dekode 0,6/0,8, kolam 8, seed 8000 + 8i + j, MMI lambda 0,5 K 8 seed 1310 -- sama dgn v32/v34):
  Mr = v32 (sft_rehearsal_pt_d464) + MMI, tanpa konteks. Dibangkitkan BARU untuk 200 pesan ini.
  S0 = gerbang lama (bm25_fakta.AMBANG) -> fakta dibacakan; selain itu Mr.             (= S di v34)
  S1 = S0, TAPI fakta hanya dipakai bila pesan berbentuk PERTANYAAN SEBAB (TANYA_SEBAB di bawah); selain itu Mr.
Aturan S1 ditetapkan SEBELUM membangkitkan; tak ada ambang yang disetel di set ini.
Lembar buta: pesan + balasan, butir identik digabung, diacak SEED + 35; konvensi nilai v29-v34.

TAFSIR (ditetapkan SEBELUM membangkitkan):
  UTAMA   : NYAMBUNG S1 lawan S0 di 121 obrolan biasa, binomial berpasangan p < 0,05 (S1 unggul) -> gerbang tanya-sebab
            memperbaiki cacat S di obrolan biasa.
  REPLIKASI: WAJAR S1 lawan Mr di 79 pesan "kenapa", p < 0,05 -> kenaikan S dari v34 tereplikasi di set baru.
  PENJAGA : WAJAR S1 lawan S0 di 121 obrolan biasa tak boleh turun dgn p < 0,05 (fakta yang dibuang S1 bisa saja balasan bagus).
  Dilaporkan: semua 200 S1 lawan Mr & S0 lawan Mr (nyambung, wajar).
  Lolos UTAMA + REPLIKASI + PENJAGA -> S1 = sistem bicara acuan baru (tanpa training). Selain itu dicatat apa adanya.
BATAS: penilai = pembuat sistem; kalimat fakta mudah dikenali; pesan "kenapa" v6-v8 bukan ditulis untuk bank fakta (lebih jujur
dari v10 tercakup).

Pakai: python uji_bicara_gerbang.py siapkan | lembar | hasil <nilai.tsv>
"""
import io
import json
import os
import random
import re
import sys

sys.path.insert(0, "data_prep")
from bm25_fakta import Bm25Fakta
import uji_bicara_konteks as k

DIR = k.DIR
CK_R = "checkpoints/sft_rehearsal_pt_d464.bin"
CK_R128 = "checkpoints/sft_rehearsal_pt_d464_t128.bin"   # skor identik persis untuk <= 64 token (perpanjang_posisi.py)
SEED = 20260925
LENGAN = ("Mr", "S0", "S1")
TANYA_SEBAB = re.compile(r"\b(kenapa|mengapa|knp|kok bisa|gimana bisa|bagaimana bisa|apa sebab(nya)?|apa penyebab(nya)?)\b")


def tanya_sebab(p):
    return bool(TANYA_SEBAB.search(p.lower()))


def pesan_baru():
    v28 = json.load(io.open(os.path.join(DIR, "calon_v28.json"), encoding="utf-8"))
    v34 = json.load(io.open(os.path.join(DIR, "calon_v34.json"), encoding="utf-8"))
    pakai = set(p for s in v34["pesan"] for p in v34["pesan"][s])
    sisa = [p for s in "678" for p in v28["pesan"][s] if p not in pakai]
    ken = [p for p in sisa if re.search(r"\bkenapa\b", p.lower())]
    obr = [p for p in sisa if not re.search(r"\bkenapa\b", p.lower())]
    return {"ken": ken, "obr": obr}


def siapkan():
    pesan = pesan_baru()
    assert len(pesan["ken"]) == 79 and len(pesan["obr"]) == 121, {s: len(x) for s, x in pesan.items()}
    m = Bm25Fakta()
    out = {"pesan": pesan, "konteks": {}, "tanya_sebab": {}, "calon": {}, "pilih": {}}
    for s, ps in pesan.items():
        out["konteks"][s] = [m.konteks(p)[0] for p in ps]
        out["tanya_sebab"][s] = [tanya_sebab(p) for p in ps]
        n = len(ps)
        hasil = k.banyak([(CK_R, ps[i], "", 8000 + k.N_CALON * i + j) for i in range(n) for j in range(k.N_CALON)])
        cal = [hasil[i * k.N_CALON:(i + 1) * k.N_CALON] for i in range(n)]
        out["calon"][s] = cal
        out["pilih"][s] = k.mmi("r35" + s, ps, [""] * n, cal, CK_R128)
        print("  %s: %d pesan | gerbang lama lolos %d | tanya-sebab %d | S1 pakai fakta %d | calon kosong %d" % (
            s, n, sum(1 for c in out["konteks"][s] if c), sum(out["tanya_sebab"][s]),
            sum(1 for c, t in zip(out["konteks"][s], out["tanya_sebab"][s]) if c and t),
            sum(1 for cs in cal for c in cs if not c)), flush=True)
    json.dump(out, io.open(os.path.join(DIR, "calon_v35.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def balasan_lengan():
    v = json.load(io.open(os.path.join(DIR, "calon_v35.json"), encoding="utf-8"))
    bal = {}
    for s in v["pesan"]:
        for i in range(len(v["pesan"][s])):
            mr = v["calon"][s][i][v["pilih"][s][i]]
            ctx = v["konteks"][s][i]
            bal[("Mr", s, i)] = mr
            bal[("S0", s, i)] = ctx or mr
            bal[("S1", s, i)] = ctx if (ctx and v["tanya_sebab"][s][i]) else mr
    return v, bal


def lembar():
    v, bal = balasan_lengan()
    unik, kunci = {}, {}
    for (l, s, i), b in bal.items():
        kk = (s, i, b)
        if kk not in unik:
            unik[kk] = len(unik)
        kunci.setdefault(unik[kk], []).append([l, s, i])
    urut = list(unik.items())
    random.Random(SEED + 35).shuffle(urut)
    id_baru = {}
    with io.open(os.path.join(DIR, "lembar_v35.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tpesan\tbalasan\tnyambung(1/0)\twajar(1/0)\n")
        for n, ((s, i, b), lama) in enumerate(urut):
            id_baru[lama] = n
            f.write("%d\t%s\t%s\t\t\n" % (n, v["pesan"][s][i], b if b else "(kosong)"))
    json.dump({str(id_baru[x]): y for x, y in kunci.items()},
              io.open(os.path.join(DIR, "kunci_v35_JANGAN_DIBUKA.json"), "w"))
    print("lembar v35: %d butir unik (dari %d balasan)" % (len(urut), len(bal)))


def hasil(path_nilai):
    from uji_berpasangan import binom_dua_sisi
    kunci = json.load(io.open(os.path.join(DIR, "kunci_v35_JANGAN_DIBUKA.json")))
    v = json.load(io.open(os.path.join(DIR, "calon_v35.json"), encoding="utf-8"))
    nilai = {}
    for b in io.open(path_nilai, encoding="utf-8").read().split("\n")[1:]:
        if b.strip():
            x = (b.split("\t") + ["", ""])[:5]
            nilai[x[0]] = (int(x[3]), int(x[4]))
    per = {}
    for idb, pasang in kunci.items():
        for l, s, i in pasang:
            per[(l, s, i)] = nilai[idb]
    kel = [("obrolan biasa (121) -- UTAMA nyambung S1-S0, PENJAGA wajar S1-S0", [("obr", i) for i in range(121)]),
           ("'kenapa' (79) -- REPLIKASI wajar S1-Mr", [("ken", i) for i in range(79)]),
           ("SEMUA 200", [(s, i) for s in ("obr", "ken") for i in range(len(v["pesan"][s]))])]
    for judul, ii in kel:
        print("  -- %s | gerbang lama lolos %d, S1 pakai fakta %d --" % (
            judul, sum(1 for s, i in ii if v["konteks"][s][i]),
            sum(1 for s, i in ii if v["konteks"][s][i] and v["tanya_sebab"][s][i])))
        for l in LENGAN:
            xs = [per[(l, s, i)] for s, i in ii]
            print("    %-3s nyambung %5.1f%%  wajar %5.1f%%" % (
                l, 100.0 * sum(a for a, _ in xs) / len(xs), 100.0 * sum(b for _, b in xs) / len(xs)))
        for x, y in (("S1", "S0"), ("S1", "Mr"), ("S0", "Mr")):
            for j, kr in ((0, "nyambung"), (1, "wajar")):
                a = sum(1 for s, i in ii if per[(x, s, i)][j] and not per[(y, s, i)][j])
                b = sum(1 for s, i in ii if per[(y, s, i)][j] and not per[(x, s, i)][j])
                print("    %-8s %-2s lawan %-2s: %d lawan %d, p = %.3g" % (kr, x, y, a, b, binom_dua_sisi(a, b)))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["siapkan"]:
        siapkan()
    elif a == ["lembar"]:
        lembar()
    elif a[:1] == ["hasil"] and len(a) == 2:
        hasil(a[1])
    else:
        print(__doc__)
