"""Menyaring korpus `cocok` supaya jawabannya BENAR-BENAR bergantung pada pertanyaannya.

KENAPA ADA
----------
Pembacaan langsung isi korpus (15 Sep 2026) menemukan banyak pasangan yang bukan tanya-jawab
sungguhan -- cuma dua baris subtitle berurutan:

    >> Kau tidak terluka?
    << Oh, si bodoh itu, Young-gu...

Pengukuran menguatkannya: MiniLM multibahasa (~118 juta parameter) cuma mencapai 47,7% di
korpus ini -- LEBIH RENDAH dari AliceBrain 1,26 juta parameter (53,1%). Bukan karena
AliceBrain lebih baik, tapi karena tugasnya memang sebagian besar TIDAK bisa diselesaikan
dari makna. 68,8% pasangan tidak berbagi satu kata pun.

KRITERIA PENYARINGAN -- terukur, bukan perasaan
-----------------------------------------------
Sinyal utamanya FREKUENSI. Kalimat yang muncul ribuan kali setelah ribuan pertanyaan
berbeda TIDAK MUNGKIN bergantung pada pertanyaan mana pun:

    5.732x  "Baiklah."
    5.637x  "Aku tidak tahu."
    4.798x  "Tentu saja."
    4.403x  "Terima kasih."

Diukur di korpus dialog bersih (2.554.776 pasangan):
    jawaban muncul <= 1x : 45,9%      kueri muncul <= 1x : 44,0%
    jawaban muncul <= 2x : 62,9%      kueri muncul <= 2x : 60,9%

Pasangan disimpan kalau KEDUANYA jarang. Jawaban jarang = spesifik. Kueri jarang =
bukan basa-basi yang diikuti apa saja.

PENGECOH JUGA DISARING
----------------------
Kalau jawaban benar spesifik tapi pengecohnya generik, tugasnya justru jadi LEBIH MUDAH --
model cukup membuang yang generik tanpa memahami apa pun. Jadi pengecoh diambil dari
kolam yang SUDAH disaring juga.

PERINGATAN
----------
Korpus hasil saringan ini ujian yang BERBEDA. Angka darinya TIDAK sebanding dengan
42,3% / 46,6% / 50,7% / 53,1% yang diukur di korpus lama. Seluruh patokan harus diukur
ULANG di korpus baru -- dan itu memang dikerjakan sebelum model mana pun dilatih di atasnya.

Pakai: python saring_cocok.py <n_blok> <keluar_train> <keluar_val> [maks_freq]
"""
import collections
import io
import os
import random
import sys

DIALOG = "../data/train_dialog_bersih.txt"
VAL_DIALOG = "../data/val_dialog.txt"
BYTE_PER_TOKEN = 3.27
MAKS_BYTE = int(120 * BYTE_PER_TOKEN)


def baca(path):
    out = []
    for b in io.open(path, encoding="utf-8", errors="replace").read().split("\n\n"):
        x = [t for t in b.strip().split("\n") if t.strip()]
        if len(x) >= 2 and x[0].startswith(">> "):
            q, a = x[0][3:].strip(), x[1][3:].strip()
            if q and 8 <= len(a) <= 80:
                out.append((q, a))
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) >= 2 else 400000
    keluar_train = sys.argv[2] if len(sys.argv) >= 3 else "../data/train_cocok_saring.txt"
    keluar_val = sys.argv[3] if len(sys.argv) >= 4 else "../data/val_cocok_saring.txt"
    maks_freq = int(sys.argv[4]) if len(sys.argv) >= 5 else 2
    # MODE ke-6 (15 Sep 2026): "acak" membuat KOLAM PEMBANDING, bukan korpus tersaring.
    #
    # KENAPA PERLU. Uji pertama membandingkan korpus tersaring (kolam 1.079.907) lawan
    # korpus penuh (kolam 2.554.776) di jumlah BLOK yang sama. Hasilnya 49,6% lawan 53,1%
    # -- tapi ujinya CACAT: menyaring memotong kolam separuh, jadi tiap pasangan terlihat
    # 2,4x lebih sering (0,74x lawan 0,31x). Mutu naik DAN keragaman turun bersamaan, dan
    # penurunan 3,5 poin itu bisa sepenuhnya dijelaskan oleh yang kedua.
    #
    # Mode ini mengambil cuplikan ACAK dari kolam penuh sampai ukurannya PERSIS SAMA
    # dengan kolam tersaring. Dengan begitu kolam, blok, arsitektur, dan validasi identik
    # -- satu-satunya yang berbeda MUTU pasangannya.
    mode = sys.argv[6] if len(sys.argv) >= 7 else "frekuensi"
    rnd = random.Random(42)

    latih = baca(DIALOG)
    val = baca(VAL_DIALOG)
    # Frekuensi dihitung di korpus BESAR: genericitas itu sifat bahasanya, bukan sifat
    # berkas. "Baiklah." generik di mana pun ia muncul.
    fa = collections.Counter(a for _, a in latih)
    fq = collections.Counter(q for q, _ in latih)

    def layak(q, a):
        return fa[a] <= maks_freq and fq[q] <= maks_freq

    if mode == "acak":
        # Ukuran target diambil dari hasil penyaringan frekuensi, supaya KOLAMNYA sama
        # persis -- bukan angka yang dikarang.
        target = len([1 for q, a in latih if layak(q, a)])
        latih_s = rnd.sample(latih, target)
        val_s = val[:]            # validasi TIDAK disaring -- ujiannya harus sama
        print("MODE ACAK: kolam dipotong ke %s (sama dengan hasil saring frekuensi)"
              % format(target, ","))
    else:
        latih_s = [(q, a) for q, a in latih if layak(q, a)]
        val_s = [(q, a) for q, a in val if layak(q, a)]
    print("PENYARINGAN (ambang frekuensi <= %d)" % maks_freq)
    print("  latih : %s -> %s  (%.1f%% disimpan)"
          % (format(len(latih), ","), format(len(latih_s), ","), 100 * len(latih_s) / len(latih)))
    print("  val   : %s -> %s  (%.1f%% disimpan)"
          % (format(len(val), ","), format(len(val_s), ","), 100 * len(val_s) / max(1, len(val))))
    print()

    # Pengecoh dari kolam yang SUDAH disaring -- kalau tidak, tugasnya jadi lebih mudah.
    bank = [a for _, a in latih_s]

    def blok(item):
        q, benar = item
        pengecoh = [x for x in rnd.sample(bank, 6) if x != benar][:2]
        kand = pengecoh + [benar]
        rnd.shuffle(kand)
        return ">> %s\n%s\n<< %d\n\n" % (q, "\n".join("- " + c for c in kand),
                                          kand.index(benar) + 1)

    train, valb = [], []
    posisi = [0, 0, 0]
    for _ in range(n):
        t = blok(rnd.choice(latih_s))
        if len(t.encode("utf-8")) <= MAKS_BYTE:
            train.append(t)
            posisi[int(t.rsplit("<< ", 1)[1].strip()) - 1] += 1
    for it in val_s[:1000]:
        t = blok(it)
        if len(t.encode("utf-8")) <= MAKS_BYTE:
            valb.append(t)
    rnd.shuffle(train)

    io.open(keluar_train, "w", encoding="utf-8", newline="\n").writelines(train)
    io.open(keluar_val, "w", encoding="utf-8", newline="\n").writelines(valb)
    tot = sum(posisi)
    print("Sebaran posisi jawaban benar: %s"
          % ", ".join("%d=%.1f%%" % (i + 1, 100 * c / tot) for i, c in enumerate(posisi)))
    print("Train : %.2f MB, %d blok -> %s"
          % (os.path.getsize(keluar_train) / 1048576, len(train), keluar_train))
    print("Val   : %.2f MB, %d blok -> %s"
          % (os.path.getsize(keluar_val) / 1048576, len(valb), keluar_val))
    print("Kolam pasangan unik setelah saring: %s" % format(len(set(latih_s)), ","))


if __name__ == "__main__":
    main()
