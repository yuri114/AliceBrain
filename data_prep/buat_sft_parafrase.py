"""Data SFT v33: REHEARSAL + KERAGAMAN PARAFRASE dengan DOSIS TETAP (15 Nov 2026).

KENAPA ADA
----------
v32 (rehearsal): fakta tidak lagi terhapus SFT (recall dev 15-25%, laten 92-96%), wajar tercakup 0 -> 22%, tapi model SALAH AMBIL
FAKTA (~70% kalimat fakta yang dibacakan adalah fakta lain). Diagnosis (diag_ambil_fakta.py): patokan BM25 pesan -> fakta top1 96%,
model hanya 16-26% -> pemetaan pertanyaan -> fakta belum dipelajari model. Dugaan: tiap fakta cuma dilatih lewat ~5 parafrase,
jadi model menghafal kalimat pertanyaan, bukan maknanya. Uji dosis 9 Nov: keragaman parafrase = tuas mengingat.

RANCANGAN (ditetapkan sebelum training; satu variabel = KERAGAMAN parafrase)
  Sama dengan buat_sft_rehearsal.py (v32) KECUALI: tiap fakta mendapat parafrase tambahan tulisan Claude
  (data/fakta_claude/parafrase/para_*.tsv, ~10 per fakta) di atas pertanyaan latih lama.
  DOSIS TETAP: tiap fakta dilihat TEPAT LIHAT_SFT = 40 kali (v32 rata ~40, ceil per fakta) -- pasangan dibagi rata
  floor(40/n), sisa 40 mod n pasangan pertama (urutan acak seed 3317) dapat satu salinan lagi. Porsi fakta ~2% seperti v32.
  Penjaga kebocoran parafrase BARU (lebih ketat dari 0,6 lama, karena penulis pernah melihat pesan uji): dibuang bila
  Jaccard kata isi >= 0,5 dengan pesan v10 mana pun, v11 mana pun, atau pertanyaan DEV fakta mana pun; juga dibuang bila
  kembar (pertanyaan lama mana pun atau parafrase baru lain). Pertanyaan lama: aturan v32 apa adanya.
  Dev tetap = data/fakta_claude/dev_pt.json (diverifikasi identik) dan tak pernah dilatih.
Keluaran: data/sft_k4_parafrase_train.tsv (lalu buat_sft.exe -> .bin, lihat jalankan_parafrase_pt_d464.ps1).
Pakai: python data_prep/buat_sft_parafrase.py
"""
import collections
import glob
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

LIHAT_SFT = 40
AMBANG_BARU = 0.5
SUMBER = os.path.join("data", "sft_k4_train.tsv")
KELUAR = os.path.join("data", "sft_k4_parafrase_train.tsv")
DEV = os.path.join("data", "fakta_claude", "dev_pt.json")


def norm(t):
    return " ".join(t.lower().strip(" ?!.").split())


def main():
    fakta = ufc.baca()
    v10 = [l.strip() for l in io.open("data/uji_bicara/pesan_v10.txt", encoding="utf-8") if l.strip()]
    v11 = [l.strip() for l in io.open("data/uji_bicara/pesan_v11.txt", encoding="utf-8") if l.strip()]
    # --- pertanyaan lama: logika v32 persis ---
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
                buang["lama: mirip v10"] += 1
            elif seen[t.lower().strip(" ?")] > 1:
                buang["lama: kembar"] += 1
            else:
                latih.append((i, t.strip(), f["jawab"].strip(), "lama"))
    assert dev == json.load(io.open(DEV, encoding="utf-8")), "dev berbeda dari dev_pt.json -- berkas fakta berubah?"
    dev_tanya = [d["tanya"] for d in dev]

    # --- parafrase baru ---
    indeks = {(f["berkas"], f["label"]): i for i, f in enumerate(fakta)}
    semua_lama = {norm(t) for f in fakta for t in f["tanya"]}
    dipakai = set()
    n_baris, tak_ketemu = 0, []
    for p in sorted(glob.glob(os.path.join("data", "fakta_claude", "parafrase", "para_*.tsv"))):
        for b in io.open(p, encoding="utf-8"):
            if not b.strip():
                continue
            bf, k, qs = b.rstrip("\n").split("\t")
            if (bf, k) not in indeks:
                tak_ketemu.append((bf, k)); continue
            i = indeks[(bf, k)]
            n_baris += 1
            for q in (x.strip() for x in qs.split("|")):
                if not q:
                    continue
                if norm(q) in semua_lama or norm(q) in dipakai:
                    buang["baru: kembar"] += 1
                elif any(ufc.jaccard(q, v) >= AMBANG_BARU for v in v10):
                    buang["baru: mirip v10"] += 1
                elif any(ufc.jaccard(q, v) >= AMBANG_BARU for v in v11):
                    buang["baru: mirip v11"] += 1
                elif any(ufc.jaccard(q, d) >= AMBANG_BARU for d in dev_tanya):
                    buang["baru: mirip dev"] += 1
                else:
                    dipakai.add(norm(q))
                    latih.append((i, q, fakta[i]["jawab"].strip(), "baru"))
    assert not tak_ketemu, "baris parafrase tanpa fakta: %s" % tak_ketemu[:5]
    assert n_baris == len(fakta), "jumlah baris parafrase %d != fakta %d" % (n_baris, len(fakta))
    dev_set = {d.strip() for d in dev_tanya}
    assert not any(t in dev_set for _, t, _, _ in latih), "pertanyaan dev bocor ke latih"
    assert all("\t" not in t and "\t" not in a and "\n" not in t + a for _, t, a, _ in latih)

    # --- dosis tetap: tiap fakta tepat LIHAT_SFT kali ---
    per = collections.defaultdict(list)
    for x in latih:
        per[x[0]].append(x)
    rnd2 = random.Random(3317)
    baris_f = []
    for i in sorted(per):
        ps = per[i][:]
        rnd2.shuffle(ps)
        n = len(ps)
        for r, (_, t, a, _) in enumerate(ps):
            salin = LIHAT_SFT // n + (1 if r < LIHAT_SFT % n else 0)
            baris_f.extend(["%s\t%s\n" % (t, a)] * salin)
    assert len(baris_f) == LIHAT_SFT * len(per)

    n_k4 = 0
    with io.open(SUMBER, encoding="utf-8", newline="") as src, io.open(KELUAR, "w", encoding="utf-8", newline="") as o:
        for b in src:
            o.write(b)
            n_k4 += 1
        o.writelines(baris_f)
    jml = collections.Counter(len(v) for v in per.values())
    asal = collections.Counter(x[3] for x in latih)
    print("%d fakta | pasangan latih %d (lama %d + baru %d) | dev %d (IDENTIK dev_pt.json)" % (
        len(fakta), len(latih), asal["lama"], asal["baru"], len(dev)))
    print("dibuang: %s" % dict(buang))
    print("pertanyaan per fakta: min %d, median %d, maks %d | tiap fakta tepat %d lihat" % (
        min(jml), sorted(len(v) for v in per.values())[len(per) // 2], max(jml), LIHAT_SFT))
    print("k4 %d baris + fakta %d baris = %d (fakta %.2f%%) -> %s" % (
        n_k4, len(baris_f), n_k4 + len(baris_f), 100.0 * len(baris_f) / (n_k4 + len(baris_f)), KELUAR))


if __name__ == "__main__":
    main()
