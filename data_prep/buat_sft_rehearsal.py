"""Data SFT REHEARSAL: sft_k4_train + pasangan FAKTA porsi kecil (14 Nov 2026, rancangan V32 di uji_bicara.py).

KENAPA ADA
----------
v31: fakta yang ditanam lewat pretraining (pengetahuan_pt_d464) TERTANAM (recall dev 12%, diskriminasi laten 86%) dengan
ongkos held-out cuma +0,007, tapi SFT 1 epoch penuh TANPA fakta MENGHAPUSNYA (recall 0, laten 59% lawan pembanding 54%) ->
uji bicara seri. Dugaan: lupa saat SFT (catastrophic forgetting). Obat baku = REHEARSAL: fakta ikut di data SFT dalam porsi
kecil, supaya model tetap melihatnya selama SFT, mulai dari model yang SUDAH punya fakta.

RANCANGAN (ditetapkan sebelum training)
  Pasangan fakta = PERSIS pasangan latih pretraining v31 (logika pemilihan sama dgn buat_pretrain_pengetahuan.py: dev seed
  1317 disisihkan, Jaccard >= 0,6 dgn v10 dibuang, kembar dibuang) -> pertanyaan DEV tetap tak pernah dilatih. Diverifikasi:
  dev yang terbentuk harus IDENTIK dgn data/fakta_claude/dev_pt.json.
  Salinan per fakta = ceil(LIHAT_SFT / pasangan latih fakta itu) -> tiap fakta ~40 lihat selama SFT 1 epoch, ~2% contoh SFT.
  (Pilihan 2%: dekat porsi pretraining 2,83% kata; v30 9,2% fakta di SFT kecil 4 epoch berongkos +0,10 -- rezim lain.)
  Baris sft_k4_train.tsv disalin UTUH & BERURUTAN di awal, pasangan fakta ditambahkan di belakang (latih_sft_gpu mengacak
  urutan contoh tiap epoch dgn seed-nya sendiri).
Keluaran: data/sft_k4_rehearsal_train.tsv (lalu buat_sft.exe -> .bin, lihat jalankan_rehearsal_pt_d464.ps1).
Pakai: python data_prep/buat_sft_rehearsal.py
"""
import collections
import io
import json
import os
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(DIR, ".."))
sys.path.insert(0, DIR)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import random
import uji_fakta_claude as ufc

LIHAT_SFT = 40
SUMBER = os.path.join("data", "sft_k4_train.tsv")
KELUAR = os.path.join("data", "sft_k4_rehearsal_train.tsv")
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
    lama = json.load(io.open(DEV, encoding="utf-8"))
    assert dev == lama, "dev berbeda dari dev_pt.json v31 -- berkas fakta berubah?"
    dev_tanya = {d["tanya"].strip() for d in dev}
    assert not any(t in dev_tanya for _, t, _ in latih), "pertanyaan dev bocor ke latih"
    assert all("\t" not in t and "\t" not in a and "\n" not in t + a for _, t, a in latih)
    per_fakta = collections.Counter(i for i, _, _ in latih)
    salin = {i: -(-LIHAT_SFT // n) for i, n in per_fakta.items()}
    baris_f = ["%s\t%s\n" % (t, a) for i, t, a in latih for _ in range(salin[i])]

    n_k4 = 0
    with io.open(SUMBER, encoding="utf-8", newline="") as src, io.open(KELUAR, "w", encoding="utf-8", newline="") as o:
        for b in src:
            o.write(b)
            n_k4 += 1
        o.writelines(baris_f)
    print("%d fakta | pasangan latih %d | dev %d (IDENTIK dev_pt.json) | dibuang %s" % (
        len(fakta), len(latih), len(dev), dict(buang)))
    print("salinan per pasangan: %s | rata %.1f lihat/fakta" % (
        dict(sorted(collections.Counter(salin.values()).items())), len(baris_f) / len(per_fakta)))
    print("k4 %d baris + fakta %d baris = %d (fakta %.2f%%) -> %s" % (
        n_k4, len(baris_f), n_k4 + len(baris_f), 100.0 * len(baris_f) / (n_k4 + len(baris_f)), KELUAR))


if __name__ == "__main__":
    main()
