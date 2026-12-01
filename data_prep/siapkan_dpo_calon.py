"""DPO LANGKAH 1 -- pesan latih + kolam calon + butir juri generator (23 Nov 2026).

Model awal DPO = sft_k5_d464 (v43 SERI -> sesuai pra-registrasi). Label = gabungan murni A+C:
  C (Sahabat-AI 9B, rubrik klasifikasi v2 = colab/juri_colab_v1_SEBELUM_c2.py, tervalidasi: presisi bukan-L 88,2%) melabeli
  SEMUA calon; label bukan-L dari C dipakai langsung; calon yang C sebut L (presisi 64,6%) dinilai ulang 1 juri panel (A).

PESAN: PEMBUKA percakapan (giliran pertama) di data/sft_k5_train.tsv -- domain sama dgn uji (pesan v41 = pembuka).
  Pembuka = baris yang pesannya BUKAN balasan baris sebelumnya. Syarat 4-30 kata, unik (huruf kecil, spasi dirapikan),
  tidak sama dgn pesan v41 mana pun. Diundi N_PESAN, seed 1500.
CALON: 8 per pesan, sft_k5_d464 dekode 0,5/0,9 (resep uji), seed 30000+8i+j. Calon kosong/identik dalam satu pesan
  dinilai sekali.
Keluaran: data/dpo/calon_dpo.json, data/dpo/butir_juri_dpo.json (id acak seed 1501) + kunci_juri_dpo.json.

Pakai: python data_prep/siapkan_dpo_calon.py [N_PESAN=500]                         (putaran 1, data/dpo)
       python data_prep/siapkan_dpo_calon.py 2000 --putaran 2                      (putaran 2, data/dpo2: seed 1510,
              seed calon 40000+8i+j, kecualikan pesan data/dpo/calon_dpo.json & pesan v44; id seed 1511)
"""
import io
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import uji_bicara_konteks as k  # noqa: E402
import uji_data_peka as v41  # noqa: E402

OUT = os.path.join("data", "dpo")
PUTARAN = {1: ("dpo", 1500, 30000, 1501), 2: ("dpo2", 1510, 40000, 1511), 3: ("dpo3", 1530, 50000, 1531), 4: ("dpo4", 1540, 60000, 1541)}
CK = ("checkpoints/sft_k5_d464.bin", 0.5, 0.9)
CK_PUTARAN = {3: "checkpoints/dpo2_k5_d464.bin", 4: "checkpoints/dpo3_k5_d464.bin"}   # putaran 3 = ITERATIF: kolam dari model DPO2


def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def pembuka(n_pesan, seed=1500, kecuali=()):
    uji = {norm(m) for m in v41.pesan()} | {norm(m) for m in kecuali}
    kand, seen, prev_bal = [], set(), None
    with io.open("data/sft_k5_train.tsv", encoding="utf-8") as f:
        for b in f:
            x = b.rstrip("\n").split("\t")
            if len(x) < 2:
                prev_bal = None
                continue
            m, r = x[0].strip(), x[1].strip()
            if m != prev_bal:
                n = norm(m)
                if 4 <= len(m.split()) <= 30 and n not in uji and n not in seen:
                    seen.add(n)
                    kand.append(m)
            prev_bal = r
    pil = random.Random(seed).sample(kand, n_pesan)
    print("pembuka kandidat %d -> diundi %d" % (len(kand), len(pil)), flush=True)
    return pil


def main():
    a = [x for x in sys.argv[1:] if x != "--putaran"]
    putaran = int(sys.argv[sys.argv.index("--putaran") + 1]) if "--putaran" in sys.argv else 1
    if "--putaran" in sys.argv:
        a.remove(str(putaran))
    n_pesan = int(a[0]) if a else 500
    nama, seed, seed_calon, seed_id = PUTARAN[putaran]
    out = os.path.join("data", nama)
    kecuali = []
    if putaran >= 2:
        kecuali += json.load(io.open(os.path.join(OUT, "calon_dpo.json"), encoding="utf-8"))["pesan"]
        kecuali += [l.rstrip("\n").split("\t")[1] for l in io.open(os.path.join("data", "uji_bicara", "pesan_v44.tsv"),
                                                                    encoding="utf-8") if l.strip()]
    if putaran >= 3:
        kecuali += json.load(io.open(os.path.join("data", "dpo2", "calon_dpo.json"), encoding="utf-8"))["pesan"]
        kecuali += [l.rstrip("\n").split("\t")[1] for l in io.open(os.path.join("data", "uji_bicara", "pesan_v45.tsv"),
                                                                    encoding="utf-8") if l.strip()]
    if putaran >= 4:
        kecuali += json.load(io.open(os.path.join("data", "dpo3", "calon_dpo.json"), encoding="utf-8"))["pesan"]
        kecuali += [l.rstrip("\n").split("\t")[1] for l in io.open(os.path.join("data", "uji_bicara", "pesan_v46.tsv"),
                                                                    encoding="utf-8") if l.strip()]
    os.makedirs(out, exist_ok=True)
    ps = pembuka(n_pesan, seed, kecuali)
    ck, suhu, top_p = CK
    ck = CK_PUTARAN.get(putaran, ck)
    print("model kolam:", ck, flush=True)
    k.SUHU, k.TOP_P = suhu, top_p
    h = k.banyak([(ck, ps[i], "", seed_calon + k.N_CALON * i + j) for i in range(n_pesan) for j in range(k.N_CALON)])
    calon = [h[i * k.N_CALON:(i + 1) * k.N_CALON] for i in range(n_pesan)]
    json.dump({"pesan": ps, "calon": {"k5": calon}}, io.open(os.path.join(out, "calon_dpo.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    butir = []   # (i, teks)
    for i, cs in enumerate(calon):
        for c in dict.fromkeys(c for c in cs if c.strip()):
            butir.append((i, c))
    r = random.Random(seed_id)
    kode = r.sample(range(100000, 999999), len(butir))
    urut = list(range(len(butir)))
    r.shuffle(urut)
    items = [{"id": kode[u], "pesan": ps[butir[u][0]], "balasan": butir[u][1]} for u in urut]
    json.dump(items, io.open(os.path.join(out, "butir_juri_dpo.json"), "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({str(kode[u]): list(butir[u]) for u in range(len(butir))},
              io.open(os.path.join(out, "kunci_juri_dpo.json"), "w", encoding="utf-8"), ensure_ascii=False)
    kosong = sum(1 for cs in calon for c in cs if not c.strip())
    print("pesan %d | calon %d (kosong %d) | butir unik untuk juri %d | rata unik/pesan %.2f" % (
        n_pesan, n_pesan * k.N_CALON, kosong, len(butir), len(butir) / n_pesan))


if __name__ == "__main__":
    main()
