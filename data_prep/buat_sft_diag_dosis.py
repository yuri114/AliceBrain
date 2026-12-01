"""Data UJI DIAGNOSTIK DOSIS (16 Nov 2026, sesudah audit besar). Bukan percobaan produksi.

PERTANYAAN: audit menemukan model v32 memilih fakta benar untuk pertanyaan yang PERNAH dilatih 28/50, tapi untuk pesan baru
cuma 8/50, dan v33 (dosis per kalimat lebih kecil) 19/50 lawan 9/50. Kalau hafalan didorong sampai hampir penuh, apakah
ketepatan di kalimat BARU ikut naik? Ya -> dosis = tuas. Datar -> hambatan di generalisasi model, bukan jumlah data fakta.

DATA (satu epoch; latih_sft_gpu mengulang berkas yang sama tiap epoch):
  pasangan fakta latih = PERSIS pasangan v32 (buat_sft_rehearsal.py: dev seed 1317 disisihkan, Jaccard >= 0,6 lawan v10
  dibuang, kembar dibuang; dev diverifikasi identik dev_pt.json) x ULANG salinan, ditambah sampel acak sft_k4_train sebanyak
  PORSI_K4 x jumlah baris fakta (seed 1611) supaya model tidak runtuh bicaranya. Dev & pesan v10 tak pernah dilatih.
Keluaran: data/sft_diag_dosis_train.tsv (lalu buat_sft.exe -> .bin; lihat jalankan_diag_dosis.ps1).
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

ULANG = 8
PORSI_K4 = 1 / 3
SUMBER = os.path.join("data", "sft_k4_train.tsv")
KELUAR = os.path.join("data", "sft_diag_dosis_train.tsv")
DEV = os.path.join("data", "fakta_claude", "dev_pt.json")


def pasangan_latih():
    """Logika v32 persis. Mengembalikan (fakta, latih [(i, tanya, jawab)], dev)."""
    fakta = ufc.baca()
    v10 = [l.strip() for l in io.open("data/uji_bicara/pesan_v10.txt", encoding="utf-8") if l.strip()]
    rnd = random.Random(1317)
    seen = collections.Counter(t.lower().strip(" ?") for f in fakta for t in f["tanya"])
    latih, dev = [], []
    for i, f in enumerate(fakta):
        j_dev = rnd.randrange(len(f["tanya"]))
        if f["kunci"]:
            dev.append({"i": i, "berkas": f["berkas"], "kunci": f["kunci"], "tanya": f["tanya"][j_dev], "jawab": f["jawab"]})
        for j, t in enumerate(f["tanya"]):
            if j == j_dev or any(ufc.jaccard(t, v) >= 0.6 for v in v10) or seen[t.lower().strip(" ?")] > 1:
                continue
            latih.append((i, t.strip(), f["jawab"].strip()))
    assert dev == json.load(io.open(DEV, encoding="utf-8")), "dev berbeda dari dev_pt.json"
    dt = {d["tanya"].strip() for d in dev}
    assert not any(t in dt for _, t, _ in latih), "pertanyaan dev bocor ke latih"
    return fakta, latih, dev


def main():
    fakta, latih, dev = pasangan_latih()
    baris_f = ["%s\t%s\n" % (t, a) for _, t, a in latih] * ULANG
    k4 = [b for b in io.open(SUMBER, encoding="utf-8", newline="") if "\t" in b]
    n_k4 = int(round(PORSI_K4 * len(baris_f)))
    sampel = random.Random(1611).sample(k4, n_k4)
    with io.open(KELUAR, "w", encoding="utf-8", newline="") as o:
        o.writelines(sampel)
        o.writelines(baris_f)
    print("%d fakta | pasangan latih %d (%d fakta) x %d = %d baris | k4 %d baris | total %d (fakta %.0f%%) -> %s" % (
        len(fakta), len(latih), len({i for i, _, _ in latih}), ULANG, len(baris_f), n_k4, n_k4 + len(baris_f),
        100.0 * len(baris_f) / (n_k4 + len(baris_f)), KELUAR))


if __name__ == "__main__":
    main()
