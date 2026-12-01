"""Pasangan SFT (pesan -> balasan) dari dialog Colab (30 Sep 2026).

KENAPA ADA
----------
Uji bicara v8: ppl turun 22,2 -> 15,0 (kapasitas 2,5x + pipa baru) tapi nyambung TIDAK bergerak
(33 vs 27%, p = 0,345). Pretraining melatih MELANJUTKAN aliran teks: chunk 64 token dipotong di mana
saja, biasanya di tengah percakapan dengan beberapa giliran sebagai konteks. Uji bicara justru
memberi SATU pesan di posisi 0 lalu meminta balasan. SFT melatih persis bentuk itu: urutan
"pesan\\r\\nbalasan\\r\\n" mulai dari posisi 0, loss HANYA di token balasan.

SUMBER: 100.000 percakapan Colab (data/colab_produksi/prod_p*_dialog.jsonl), filter kebocoran SAMA
dengan buat_pretrain_colab.py (percakapan yang memuat ucapan dev/ujian XPersona dibuang utuh), plus
pesan uji bicara v5 (data/uji_bicara/pesan_v5.txt) -- pasangan yang pesannya sama dengan pesan v5
dibuang. Hanya korpus Colab (bukan XPersona terjemahan): gaya yang diuji v5 = obrolan santai.

PEMBAGIAN per PERCAKAPAN (bukan per pasangan): 2% percakapan -> val, supaya giliran satu percakapan
tak terbelah. CATATAN: semua percakapan ini SUDAH dilihat model saat pretraining, jadi val SFT hanya
pemantau overfit; ukuran sebenarnya tetap uji bicara (pesan v5 tak pernah dilihat).

KELUARAN: data/sft_train.tsv, data/sft_val.tsv -- satu pasangan per baris: pesan<TAB>balasan.
Lalu: ./buat_sft.exe data/sft_train.tsv data/vocab_cerita.bpe data/sft_train.bin (dan val).

Pakai: python data_prep/buat_pasangan_sft.py
"""
import glob
import io
import json
import os
import random

from buat_pretrain_besar import DATA, DEV, UJI, norm, ucapan

SUMBER = sorted(glob.glob(os.path.join(DATA, "colab_produksi", "prod_p*_dialog.jsonl")))
# Tahap 2 (2 Okt 2026): `python buat_pasangan_sft.py tahap2` = semua potongan (p01-p20) -> sft_k2_{train,val}.tsv.
# Tanpa argumen = perilaku lama persis (p01-p10 -> sft_{train,val}.tsv).
import sys as _sys
# Tahap 3 (5 Okt 2026): `tahap3` = p01-p27 -> sft_k3_*. `tahap2` dikunci ke p01-p20.
# Tahap 4 (13 Okt 2026): `tahap4` = p01-p36 -> sft_k4_*. BEDA dari tahap 2-3: percakapan yang memuat pesan uji
# v5/v6/v7 PERSIS dibuang UTUH (sama dengan saringan korpus pretraining) -- tahap 3 hanya membuang pasangan berpesan v5.
# Tahap 5 (15 Okt 2026): `tahap5` = p01-p60 -> sft_k5_*, saringan sama dengan tahap 4.
TAHAP5 = _sys.argv[1:] == ["tahap5"]
TAHAP4 = _sys.argv[1:] == ["tahap4"] or TAHAP5
TAHAP3 = _sys.argv[1:] == ["tahap3"] or TAHAP4
TAHAP2 = _sys.argv[1:] == ["tahap2"] or TAHAP3
AWALAN = "sft_k5" if TAHAP5 else "sft_k4" if TAHAP4 else "sft_k3" if TAHAP3 else "sft_k2" if TAHAP2 else "sft"
SUMBER = [f for f in SUMBER if int(os.path.basename(f)[6:8]) <= (60 if TAHAP5 else 36 if TAHAP4 else 27 if TAHAP3 else 20 if TAHAP2 else 10)]
V5 = os.path.join(DATA, "uji_bicara", "pesan_v5.txt")
FRAKSI_VAL = 0.02


def main():
    terlarang = ucapan(UJI) | ucapan(DEV)
    pesan_v5 = {norm(l.strip()) for l in io.open(V5, encoding="utf-8") if l.strip()}
    if TAHAP4:
        terlarang |= {norm(l.strip()) for u in ("pesan_v5.txt", "pesan_v6.txt", "pesan_v7.txt")
                      for l in io.open(os.path.join(DATA, "uji_bicara", u), encoding="utf-8") if l.strip()}
    percakapan = []
    for f in SUMBER:
        percakapan += [json.loads(l)["giliran"] for l in io.open(f, encoding="utf-8")]
    simpan, bocor = [], 0
    for c in percakapan:
        c = [" ".join(t.split()) for t in c]
        if any(norm(t) in terlarang for t in c):
            bocor += 1
            continue
        simpan.append(c)
    random.Random(3009).shuffle(simpan)
    n_val = int(len(simpan) * FRAKSI_VAL)
    bagian = {"val": simpan[:n_val], "train": simpan[n_val:]}
    print("percakapan %d | bocor dibuang %d | train %d | val %d"
          % (len(percakapan), bocor, len(bagian["train"]), len(bagian["val"])))
    for nama, kumpulan in bagian.items():
        n, kena_v5, kosong = 0, 0, 0
        with io.open(os.path.join(DATA, "%s_%s.tsv" % (AWALAN, nama)), "w", encoding="utf-8", newline="\n") as f:
            for c in kumpulan:
                for a, b in zip(c, c[1:]):
                    if not a or not b or "\t" in a or "\t" in b:
                        kosong += 1
                        continue
                    if norm(a) in pesan_v5:
                        kena_v5 += 1
                        continue
                    f.write("%s\t%s\n" % (a, b))
                    n += 1
        print("  %s: %d pasangan (dibuang: pesan = v5 %d, kosong/tab %d)" % (nama, n, kena_v5, kosong))


if __name__ == "__main__":
    main()
