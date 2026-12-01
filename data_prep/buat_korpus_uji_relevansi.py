"""Korpus sintetis untuk MEMISAHKAN batas kapasitas dari batas data.

PERTANYAAN YANG DIJAWAB
-----------------------
Tahap 2a & 2b menunjukkan model 2,9 juta parameter belajar BENTUK dengan andal (struktur
giliran, register bicara, 83% tag emosi sah) tapi tidak belajar MAKNA (jawaban tidak
relevan dengan pertanyaan). Ada dua penjelasan yang belum terpisahkan:

  (a) KAPASITAS -- 2,9 juta parameter memang terlalu kecil untuk relevansi
  (b) DATA      -- model belum pernah diberi cukup contoh yang benar-benar relevan
                   (400rb pasangan subtitle sering TIDAK menjawab; 1.191 pasangan Alice
                   terlalu sedikit dan sudah overfit sebelum sempat belajar)

Korpus ini menyingkirkan (b) sepenuhnya: relevansinya sepele, konsisten 100%, dan
contohnya ratusan ribu. Kalau model TETAP gagal, penjelasan yang tersisa cuma kapasitas.

DUA TUGAS, KEDUANYA BISA DIPERIKSA MESIN
-----------------------------------------
  SALIN : ">> aku suka gunung"        -> "<< [netral] gunung emang bagus."
          Jawaban wajib memuat kata dari pertanyaan. Ini uji paling dasar: apakah
          keluaran model bergantung pada ISI masukan sama sekali.

  PILIH : ">> gunung atau lautan?"    -> "<< [netral] Aku pilih gunung."
          Wajib memilih yang PERTAMA dari dua. Menuntut perhatian selektif, bukan
          sekadar menyalin satu-satunya kata yang ada.

KENAPA POLA KALIMATNYA DIVARIASIKAN
------------------------------------
Kalau template-nya cuma satu, model bisa lulus dengan menyalin "kata di posisi ke-3"
tanpa memakai isinya sama sekali. Beberapa pola dengan panjang berbeda memaksa penyalinan
berdasarkan ISI, bukan posisi.

KENAPA KATA UJI DIPISAH
-----------------------
Kata untuk validasi TIDAK PERNAH muncul di data latih. Model yang cuma menghafal pasangan
akan gagal total di sini; hanya model yang benar-benar belajar "salin kata dari pertanyaan"
yang lulus. Tanpa pemisahan ini, hasil bagus tidak membuktikan apa pun.

CARA PAKAI
----------
    python buat_korpus_uji_relevansi.py [n_per_tugas]      default 100000
"""
import collections
import os
import random
import re
import sys

KORPUS = "../data/train_200mb.txt"
KELUAR_TRAIN = "../data/train_relevansi2.txt"
KELUAR_VAL = "../data/val_relevansi2.txt"
BYTE_PER_TOKEN = 3.27

# CACAT VERSI PERTAMA (2 Sep 2026) dan perbaikannya.
# Versi pertama memakai 1.600 kata latih di 100.000 contoh -- tiap kata muncul ~62 kali.
# Itu cukup untuk MENGHAFAL 1.600 asosiasi ("lihat 'pantai' -> keluarkan 'pantai'") tanpa
# pernah membentuk operasi menyalin yang umum. Akibatnya kegagalan di kata asing sudah
# pasti, dan ujinya TIDAK BISA membedakan "tidak punya mekanisme menyalin" dari "menghafal
# 1.600 pasangan" -- dua kesimpulan yang sangat berbeda.
#
# Perbaikannya: kosakata jauh lebih besar sehingga tiap kata cuma muncul beberapa kali.
# Menghafal jadi mustahil, dan satu-satunya cara lulus adalah membentuk operasi menyalin
# yang benar-benar berlaku umum. Angka pengulangan per kata DICETAK supaya syarat ini
# selalu terlihat, bukan diasumsikan.

# Kata fungsi dibuang: yang dibutuhkan kata isi yang bisa jadi "topik" kalimat.
BUANG = {"yang", "dan", "itu", "ini", "tidak", "untuk", "dengan", "akan", "sudah",
         "bisa", "ada", "apa", "kita", "dia", "nya", "tak", "pada", "juga", "saja",
         "kalau", "atau", "seperti", "mereka", "kami", "adalah", "aku", "kamu", "kau",
         "saya", "dari", "dalam", "kau", "lagi", "masih", "harus", "mau", "gak",
         "banget", "orang", "punya", "bilang", "sama", "buat", "jadi", "tapi", "kan",
         "aja", "udah", "gitu", "kayak", "emang", "nggak", "iya", "yaa", "deh"}

POLA_SALIN = [
    "aku suka {w}",
    "menurutku {w} bagus",
    "kemarin aku lihat {w}",
    "gimana menurutmu soal {w}",
]
JAWAB_SALIN = "[netral] {w} emang bagus."

POLA_PILIH = [
    "{a} atau {b}?",
    "pilih {a} atau {b}",
    "kamu lebih suka {a} atau {b}?",
]
JAWAB_PILIH = "[netral] Aku pilih {a}."


def ambil_kata(path: str, n: int):
    """Kata paling sering dari korpus -- kosakata yang memang dikuasai tokenizer."""
    c = collections.Counter()
    with open(path, encoding="utf-8", errors="replace") as f:
        for baris in f:
            for w in re.findall(r"[a-z]{4,10}", baris.lower()):
                if w not in BUANG:
                    c[w] += 1
    return [w for w, _ in c.most_common(n)]


def main():
    n_tugas = int(sys.argv[1]) if len(sys.argv) >= 2 else 100000
    n_kata = int(sys.argv[2]) if len(sys.argv) >= 3 else 40000
    if not os.path.exists(KORPUS):
        raise SystemExit("korpus tidak ada: %s" % KORPUS)

    print("Mengambil kosakata dari %s..." % os.path.basename(KORPUS))
    kata = ambil_kata(KORPUS, n_kata)
    random.seed(42)
    random.shuffle(kata)
    batas = int(len(kata) * 0.8)
    latih, uji = kata[:batas], kata[batas:]
    print("  %d kata: %d untuk latih, %d DITAHAN untuk uji" % (len(kata), len(latih), len(uji)))
    ulang = n_tugas / max(1, len(latih))
    print("  tiap kata latih muncul ~%.1f kali di tugas SALIN" % ulang)
    if ulang > 10:
        print("  !! PERINGATAN: %.0f kali per kata cukup untuk MENGHAFAL asosiasi." % ulang)
        print("     Kalau begitu, gagal di kata asing tidak membuktikan apa-apa soal")
        print("     kemampuan menyalin. Perbesar kosakata atau kecilkan jumlah contoh.")
    else:
        print("  -> terlalu jarang untuk dihafal; lulus hanya mungkin lewat operasi menyalin umum")
    print("  contoh latih:", ", ".join(latih[:8]))
    print("  contoh uji  :", ", ".join(uji[:8]))
    print()

    def bikin(kosakata, n):
        baris = []
        for _ in range(n):
            w = random.choice(kosakata)
            p = random.choice(POLA_SALIN).format(w=w)
            baris.append(">> %s\n<< %s\n\n" % (p, JAWAB_SALIN.format(w=w)))
        for _ in range(n):
            a, b = random.sample(kosakata, 2)
            p = random.choice(POLA_PILIH).format(a=a, b=b)
            baris.append(">> %s\n<< %s\n\n" % (p, JAWAB_PILIH.format(a=a)))
        random.shuffle(baris)
        return baris

    train = bikin(latih, n_tugas)
    val = bikin(uji, 500)

    with open(KELUAR_TRAIN, "w", encoding="utf-8") as f:
        f.writelines(train)
    with open(KELUAR_VAL, "w", encoding="utf-8") as f:
        f.writelines(val)

    bt, bv = os.path.getsize(KELUAR_TRAIN), os.path.getsize(KELUAR_VAL)
    print("Train : %.2f MB, %d contoh (%d salin + %d pilih) -> %s"
          % (bt / 1048576, len(train), n_tugas, n_tugas, KELUAR_TRAIN))
    print("Val   : %.2f MB, %d contoh -- SEMUA memakai kata yang tak pernah dilatih -> %s"
          % (bv / 1048576, len(val), KELUAR_VAL))
    print("Token : ~%.2f juta latih" % (bt / BYTE_PER_TOKEN / 1e6))
    print()
    print("Contoh:")
    for t in train[:4]:
        for b in t.rstrip().split("\n"):
            print("  " + b)
        print()


if __name__ == "__main__":
    main()
