"""Korpus YA/TIDAK -- memisahkan "tidak bisa membandingkan" dari "tidak bisa mengindeks".

KENAPA ADA
----------
Uji `cocok` (pilih 1 dari 3 kandidat) gagal total di dua ukuran model:

  acak murni                          33%
  d256 (2,88 jt param)                35%
  d512 (7,32 jt param)                39%
  patokan hitung-kata (tanpa model)   46%

Dan pembelahan 7 Sep 2026 menunjukkan kegagalannya menyeluruh: d512 mendapat 28% di kasus
yang kandidat benarnya BERTUMPANG-TINDIH kata dengan pertanyaan, dan 32% di kasus tanpa
tumpang-tindih. Keduanya di bawah/setara acak -- model tidak memanfaatkan sinyal termudah
yang ada sekalipun.

Itu MELEMAHKAN hipotesis seq_len: tumpang-tindih kata adalah sinyal LOKAL, contohnya cuma
39 token median, dan jendela konteks sudah 128. Kalau sinyal sedekat itu tidak tertangkap,
memperpanjang jendela hampir pasti tidak menolong.

YANG DIPISAHKAN DI SINI
-----------------------
Format `cocok` menuntut TIGA hal sekaligus:
  1. membandingkan pertanyaan dengan tiap kandidat
  2. menghitung posisi kandidat yang cocok
  3. mengeluarkan angka yang mewakili posisi itu

Langkah 2 dan 3 itu INDIREKSI -- memetakan "kandidat ketiga" ke token "3" tidak ada
hubungannya dengan makna. Kegagalan bisa ada di mana saja, dan `cocok` tidak memisahkannya.

Bentuk ya/tidak membuang langkah 2 dan 3 sepenuhnya:

    >> Apa mereka punya dasar?
    - Dasarnya adalah aku keren dan koneksi Harvard lambat.
    << ya

    >> Apa mereka punya dasar?
    - Terima kasih alatnya, menyusup jadi mudah.
    << tidak

  BISA        -> kemampuan membandingkan ADA; yang menghalangi format indeksnya
  TETAP ~50%  -> membandingkan dua teks memang di luar jangkauan skala ini, dan itu
                 kesimpulan jauh lebih kuat daripada yang dipunya sekarang

DISIPLIN
--------
Ya dan tidak SEIMBANG 50/50 -- kalau timpang, model bisa lulus dengan selalu menjawab satu
sisi. Sebarannya dicetak supaya syarat ini terlihat, bukan diasumsikan.
Pasangan validasi berasal dari val_dialog.txt (film berbeda dari data latih).

CARA PAKAI
----------
    python buat_korpus_yatidak.py [n_contoh]        default 200000
"""
import os
import random
import sys

DIALOG = "../data/train_dialog.txt"
VAL_DIALOG = "../data/val_dialog.txt"
KELUAR_TRAIN = "../data/train_yatidak.txt"
KELUAR_VAL = "../data/val_yatidak.txt"
BYTE_PER_TOKEN = 3.27
MAKS_BYTE = int(120 * BYTE_PER_TOKEN)


def muat(path):
    keluar = []
    for blok in open(path, encoding="utf-8").read().split("\n\n"):
        baris = blok.strip().split("\n")
        if len(baris) < 2 or not baris[0].startswith(">> "):
            continue
        q, a = baris[0][3:].strip(), baris[1][3:].strip()
        if q and 8 <= len(a) <= 80:
            keluar.append((q, a))
    return keluar


def main():
    n = int(sys.argv[1]) if len(sys.argv) >= 2 else 200000
    rnd = random.Random(42)

    train_p = muat(DIALOG)
    val_p = muat(VAL_DIALOG)
    print("Pasangan tersedia : %d latih, %d uji" % (len(train_p), len(val_p)))
    bank_train = [a for _, a in train_p]
    bank_val = [a for _, a in val_p]

    def blok(item, bank, betul):
        q, asli = item
        a = asli if betul else rnd.choice(bank)
        if not betul and a == asli:
            return None
        return ">> %s\n- %s\n<< %s\n\n" % (q, a, "ya" if betul else "tidak")

    def bikin(sumber, bank, jml):
        keluar = []
        while len(keluar) < jml:
            betul = len(keluar) % 2 == 0           # seimbang 50/50 secara konstruksi
            t = blok(rnd.choice(sumber), bank, betul)
            if t and len(t.encode("utf-8")) <= MAKS_BYTE:
                keluar.append(t)
        rnd.shuffle(keluar)
        return keluar

    train = bikin(train_p, bank_train, n)
    val = bikin(val_p, bank_val, 1000)

    for nama, kel in (("latih", train), ("uji", val)):
        ya = sum(1 for t in kel if t.rstrip().endswith("ya"))
        print("  sebaran %-5s : ya %.1f%%, tidak %.1f%%  (harus ~50/50)"
              % (nama, 100 * ya / len(kel), 100 * (len(kel) - ya) / len(kel)))

    with open(KELUAR_TRAIN, "w", encoding="utf-8") as f:
        f.writelines(train)
    with open(KELUAR_VAL, "w", encoding="utf-8") as f:
        f.writelines(val)

    bt, bv = os.path.getsize(KELUAR_TRAIN), os.path.getsize(KELUAR_VAL)
    print()
    print("Train : %.2f MB, %d contoh -> %s" % (bt / 1048576, len(train), KELUAR_TRAIN))
    print("Val   : %.2f MB, %d contoh -> %s" % (bv / 1048576, len(val), KELUAR_VAL))
    print("Token : ~%.2f juta latih   (acak murni = 50%%)" % (bt / BYTE_PER_TOKEN / 1e6))
    print()
    print("Contoh:")
    for t in train[:2]:
        print("  " + t.rstrip().replace("\n", "\n  "))
        print()


if __name__ == "__main__":
    main()
