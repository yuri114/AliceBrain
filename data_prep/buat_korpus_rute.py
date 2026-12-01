"""Korpus PERUTEAN -- mengukur fungsi INTI AliceBrain secara langsung.

PERAN ALICEBRAIN (ditetapkan 3 Sep 2026)
-----------------------------------------
Lapisan pertama: kepribadian yang berbicara, sekaligus penjembatan ke spesialis lain
(Qwen Math, Qwen Code, model pengetahuan umum) dan ke kontrol Windows. Alasannya RAM dan
latensi -- gemma2-2B memakan ~1,5-2,6 GB dan menjawab dalam detik padahal pengetahuannya
tidak dipakai untuk peran ini; AliceBrain ~11 MB dan milidetik.

VERSI 1 GAGAL KARENA CACAT RANCANGAN -- DAN ITU KESALAHAN YANG BERULANG
------------------------------------------------------------------------
Versi pertama memakai 40 template latih yang didaftar manual. Hasilnya: 5/5 SEMPURNA di
template latih, 1/100 di template uji -- model menghafal 40 pola alih-alih menangkap
maksud, karena menghafal 40 pola jauh lebih murah.

Itu persis kesalahan yang sama dengan uji relevansi versi 1 (1.600 kata x 62 kemunculan).
Bedanya: di sana keragaman ISIAN yang kurang, di sini keragaman BENTUK KALIMAT. Keragaman
isian versi pertama sudah diperiksa teliti; bentuk kalimatnya tidak diperiksa sama sekali,
padahal di tugas perutean justru bentuk yang harus digeneralisasi.

PERBAIKAN: BENTUK KALIMAT DIBANGUN KOMBINATORIAL
-------------------------------------------------
Bentuk tidak lagi didaftar manual, melainkan dirakit dari bagian-bagian yang bisa
dikombinasikan (pembuka x kata kerja x akhiran x susunan). Dari beberapa daftar pendek
keluar ribuan bentuk permukaan per kategori -- terlalu banyak untuk dihafal.

PEMBAGIAN LATIH/UJI: PER KOMBINASI, BUKAN PER BAGIAN
-----------------------------------------------------
Semua BAGIAN muncul di latihan, tapi KOMBINASI yang dipakai uji tidak pernah muncul. Jadi
yang diukur generalisasi komposisional -- merakit ulang bagian yang dikenal jadi kalimat
yang belum pernah dilihat. Itu yang sebenarnya terjadi waktu pengguna bicara bebas.

Kalau bagiannya sendiri yang ditahan (mis. "nyalain" cuma ada di uji), model tidak punya
jalan apa pun untuk menebak artinya -- itu menguji hal yang mustahil, bukan hal yang sulit.

CARA PAKAI
----------
    python buat_korpus_rute.py [n_per_kategori]      default 20000
"""
import itertools
import os
import random
import sys

KELUAR_TRAIN = "../data/train_rute.txt"
KELUAR_VAL = "../data/val_rute.txt"
BYTE_PER_TOKEN = 3.27

APP = ["chrome", "notepad", "spotify", "discord", "steam", "kalkulator", "explorer",
       "vscode", "obs", "telegram", "firefox", "excel", "paint", "word", "zoom"]
TOPIK = ["ibu kota jepang", "penemu lampu", "gunung tertinggi", "planet terbesar",
         "presiden pertama indonesia", "sungai terpanjang", "penulis laskar pelangi",
         "mata uang thailand", "benua terkecil", "pencipta lagu indonesia raya",
         "hewan tercepat", "bahasa terbanyak dipakai"]
BAHASA = ["python", "javascript", "java", "c++", "rust", "go", "kotlin", "php"]
OBJEK_CODE = ["script", "fungsi", "class", "loop", "array", "API", "koneksi database",
              "sorting", "error handling", "unit test"]

BUKA = "".split()  # placeholder agar linter tenang; daftar sebenarnya di bawah


def bentuk_kontrol():
    pembuka = ["", "tolong ", "coba ", "bisa ", "minta ", "aku mau ", "eh "]
    kerja = ["buka", "bukain", "bukakan", "nyalain", "nyalakan", "jalanin", "jalankan",
             "aktifkan", "hidupin", "tutup", "tutupin", "matiin", "matikan", "minimize",
             "kecilin", "restart"]
    akhiran = ["", " dong", " ya", " sekarang", " dulu", " nya", " deh", " bentar"]
    susunan = ["{p}{k} {x}{a}", "{p}{k} aplikasi {x}{a}"]
    return [(s, p, k, a) for s in susunan for p in pembuka for k in kerja for a in akhiran]


def bentuk_math():
    pembuka = ["", "tolong ", "coba ", "bisa ", "eh "]
    kerja = ["berapa {A} {O} {B}", "{A} {O} {B} berapa", "hitung {A} {O} {B}",
             "itungin {A} {O} {B}", "hasil {A} {O} {B} berapa",
             "kalau {A} {O} {B} jadi berapa", "hitungin {A} {O} {B}",
             "{A} {O} {B} hasilnya berapa"]
    akhiran = ["", " dong", " ya", " deh", " sih"]
    op = ["kali", "dikali", "dikalikan", "tambah", "ditambah", "plus", "kurang",
          "dikurangi", "minus", "bagi", "dibagi"]
    return [("{p}{k}{a}", p, k.replace("{O}", o), a)
            for p in pembuka for k in kerja for o in op for a in akhiran]


def bentuk_code():
    pembuka = ["", "tolong ", "coba ", "ajarin ", "bantu ", "eh "]
    kerja = ["bikinin {C} pakai {x}", "buatin {C} di {x}", "gimana cara bikin {C} di {x}",
             "contoh {C} {x} dong", "cara bikin {C} pakai {x}", "kenapa {C} {x} ku error",
             "debug {C} {x} ini", "{C} {x} ku kok lambat", "cara handle {C} di {x}",
             "ajarin bikin {C} pakai {x}"]
    akhiran = ["", " dong", " ya", " deh", " gimana"]
    return [("{p}{k}{a}", p, k, a) for p in pembuka for k in kerja for a in akhiran]


def bentuk_tahu():
    pembuka = ["", "tolong ", "coba ", "eh ", "btw "]
    kerja = ["siapa {x}", "apa itu {x}", "{x} itu apa", "{x} itu apa sih",
             "jelasin {x}", "jelaskan soal {x}", "kamu tau {x}", "tau ga soal {x}",
             "info tentang {x}", "ceritain tentang {x}", "kapan {x} ditemukan",
             "dimana letak {x}", "kasih tau soal {x}"]
    akhiran = ["", " dong", " ya", " deh", " ga", " sih"]
    return [("{p}{k}{a}", p, k, a) for p in pembuka for k in kerja for a in akhiran]


def bentuk_ngobrol():
    pembuka = ["", "eh ", "btw ", "hei "]
    kerja = ["kamu lagi apa", "lagi ngapain kamu", "gimana kabarmu", "apa kabar",
             "kamu udah makan belum", "aku capek banget", "aku lagi sedih",
             "aku seneng banget", "hari ini panas", "hari ini dingin",
             "kamu pernah bosen ga", "aku baru selesai kerja", "kamu suka apa",
             "aku ngantuk", "besok aku libur", "kamu lagi sibuk ga"]
    akhiran = ["", " nih", " ya", " deh", " sih", " banget"]
    return [("{p}{k}{a}", p, k, a) for p in pembuka for k in kerja for a in akhiran]


BENTUK = {"kontrol": bentuk_kontrol, "math": bentuk_math, "code": bentuk_code,
          "tahu": bentuk_tahu, "ngobrol": bentuk_ngobrol}


def isi(kat, s, p, k, a, rnd):
    t = s.format(p=p, k=k, a=a, x="{x}")
    if kat == "kontrol":
        t = t.replace("{x}", rnd.choice(APP))
    elif kat == "math":
        t = t.replace("{A}", str(rnd.randint(2, 99))).replace("{B}", str(rnd.randint(2, 99)))
    elif kat == "code":
        t = t.replace("{C}", rnd.choice(OBJEK_CODE)).replace("{x}", rnd.choice(BAHASA))
    elif kat == "tahu":
        t = t.replace("{x}", rnd.choice(TOPIK))
    return " ".join(t.split())


def main():
    n = int(sys.argv[1]) if len(sys.argv) >= 2 else 20000
    rnd = random.Random(42)

    train, val = [], []
    print("Bentuk permukaan per kategori (dirakit kombinatorial, bukan didaftar):")
    for kat, fn in BENTUK.items():
        semua = fn()
        rnd.shuffle(semua)
        batas = int(len(semua) * 0.8)
        b_latih, b_uji = semua[:batas], semua[batas:]
        print("  %-8s %6d bentuk -> %5d latih, %5d UJI (kombinasi uji tak pernah dilatih)"
              % (kat, len(semua), len(b_latih), len(b_uji)))
        for _ in range(n):
            s, p, k, a = rnd.choice(b_latih)
            train.append(">> %s\n<< [%s]\n\n" % (isi(kat, s, p, k, a, rnd), kat))
        for _ in range(60):
            s, p, k, a = rnd.choice(b_uji)
            val.append(">> %s\n<< [%s]\n\n" % (isi(kat, s, p, k, a, rnd), kat))
    rnd.shuffle(train)
    rnd.shuffle(val)

    with open(KELUAR_TRAIN, "w", encoding="utf-8") as f:
        f.writelines(train)
    with open(KELUAR_VAL, "w", encoding="utf-8") as f:
        f.writelines(val)

    bt, bv = os.path.getsize(KELUAR_TRAIN), os.path.getsize(KELUAR_VAL)
    print()
    print("Train : %.2f MB, %d contoh -> %s" % (bt / 1048576, len(train), KELUAR_TRAIN))
    print("Val   : %.2f MB, %d contoh -> %s" % (bv / 1048576, len(val), KELUAR_VAL))
    print("Token : ~%.2f juta latih" % (bt / BYTE_PER_TOKEN / 1e6))
    print()
    print("Contoh UJI (kombinasi belum pernah dilihat, bagiannya dikenal):")
    for t in val[:6]:
        print("  " + t.rstrip().replace("\n", "  |  "))


if __name__ == "__main__":
    main()
