"""Korpus JALUR MAKNA bagian TEMPLAT: label PASTI benar oleh konstruksi (opsi C, 26 Sep).

KENAPA ADA
----------
Model lokal gagal di uji asap (26 Sep): ~2 dari 8 butir berlabel benar, 9 dtk/butir. Opsi C
yang dipilih user: tulisan Claude (per batch) untuk KERAGAMAN + templat ini untuk VOLUME.
Tiap butir: S, P (makna sama, kata beda), K (kata nyaris sama, makna beda), K2 (makna = K,
kata beda) -- format sama dengan hasilkan_makna.py, jadi perakit 2x2 memakai keduanya.

LOGIKA, BUKAN DAFTAR KALIMAT
---------------------------
Tiap kategori punya BENTUK LOGIS dan beberapa REALISASI permukaan per bentuk:
    kuantor : SEMUA / TIDAK-ADA / BEBERAPA / TIDAK-SEMUA, masing-masing 3-4 realisasi
    negasi  : pasangan komplementer (terbuka/tertutup ...) -- "tidak terbuka" = "tertutup"
    banding : A lebih X dari B  =  B lebih ANTONIM(X) dari A  =  B kalah X dibanding A
    peran   : aktif / pasif / pasif+oleh / kalimat "yang"
P = bentuk SAMA, realisasi lain. K = bentuk LAIN, realisasi yang kata-samanya TERBANYAK dengan
S. K2 = bentuk K, realisasi lain. Label tak bergantung penilaian siapa pun.

KETERBATASAN YANG DIKETAHUI (dicatat sebelum melatih)
----------------------------------------------------
Kalimatnya kaku dan mirip gaya uji struktur -> kategori yang DILATIH di uji struktur hanya
DALAM-SEBARAN. Bukti transfer tetap waktu & relasi, yang tak dibangkitkan di sini (tak ada
sebelum/sesudah/setelah, tak ada "X adalah kakak Y"). Pasangan negasi dipilih yang benar-benar
komplementer; "tidak suka" != "benci", jadi suka/benci SENGAJA tidak dipakai.

Pakai: python data_prep/buat_makna_templat.py [n_per_kategori]   (bawaan 5000)
"""
import collections
import io
import os
import random
import re
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
KELUAR = os.path.abspath(os.path.join(DIR, "..", "data", "makna_templat.tsv"))

NAMA = ["Rina", "Budi", "Sari", "Dimas", "Tika", "Andi", "Mira", "Joko", "Lina", "Rudi", "Nina",
        "Bayu", "Wati", "Eko", "Putri", "Fajar", "Dewi", "Agus", "Maya", "Hendra", "Lily", "Tom",
        "Ben", "Sam", "Mia", "Ana", "Dodi", "Yuni", "Raka", "Sinta", "Tono", "Intan", "Galih",
        "Ratna", "Bima", "Citra", "Doni", "Ayu", "Reza", "Lala"]
# tanpa "anak itu"/"tetangga baru itu": "Yang ... adalah anak itu" kena pola relasi (DITAHAN)
MAKHLUK = ["kucing itu", "anjing kecil itu", "bocah itu", "penghuni baru itu", "penjaga toko itu",
           "pelatih tim", "polisi itu", "sopir bus itu", "monyet itu",   # tanpa kata kerabat:
                                                                        # "adalah adik ..." = relasi (DITAHAN)
           "si kembar", "petugas parkir", "teman sebangkunya", "wartawan itu", "kurir paket itu"]
TEMPAT = ["di taman", "di sekolah", "di depan rumah", "di pasar", "di lapangan", "di halte",
          "di kantin", "di jalan", "di pantai", "di stasiun", "tadi pagi", "kemarin sore",
          "di perpustakaan", "di kebun", "di dekat sungai", ""]

# (aktif, pasif) -- objek & subjek sama-sama makhluk, jadi pertukaran peran bermakna
KERJA = [("memeluk", "dipeluk"), ("mengejar", "dikejar"), ("memanggil", "dipanggil"),
         ("menolong", "ditolong"), ("mencari", "dicari"), ("menunggu", "ditunggu"),
         ("memukul", "dipukul"), ("mendorong", "didorong"), ("menarik", "ditarik"),
         ("menggendong", "digendong"), ("mengajak", "diajak"), ("menjemput", "dijemput"),
         ("mengantar", "diantar"), ("menemani", "ditemani"), ("menghibur", "dihibur"),
         ("memarahi", "dimarahi"), ("memuji", "dipuji"), ("menegur", "ditegur"),
         ("mengikuti", "diikuti"), ("meniru", "ditiru"), ("menyapa", "disapa"),
         ("menelepon", "ditelepon"), ("mengunjungi", "dikunjungi"), ("menendang", "ditendang"),
         ("mengalahkan", "dikalahkan"), ("membangunkan", "dibangunkan"), ("mengajari", "diajari"),
         ("membantu", "dibantu"), ("menipu", "ditipu"), ("menyelamatkan", "diselamatkan"),
         ("menyambut", "disambut"), ("mengusir", "diusir"), ("menangkap", "ditangkap"),
         ("mengintip", "diintip"), ("menertawakan", "ditertawakan"), ("mencubit", "dicubit"),
         ("menggoda", "digoda"), ("menyuapi", "disuapi"), ("menantang", "ditantang"),
         ("melindungi", "dilindungi")]

# banding: (kelas benda, [(sifat, antonim)])
BANDING = [
    (NAMA, [("tinggi", "pendek"), ("tua", "muda"), ("kuat", "lemah"), ("rajin", "malas"),
            ("gemuk", "kurus"), ("sabar", "pemarah"), ("kaya", "miskin")]),
    (["tas merah itu", "kotak kayu ini", "koper Rina", "ransel biru", "karung beras itu",
      "kardus di gudang", "tas sekolah adikku"], [("berat", "ringan"), ("besar", "kecil"),
                                                  ("mahal", "murah")]),
    (["buku cerita ini", "kamus tebal itu", "majalah bekas", "novel baru Dimas", "buku tulisku",
      "komik lama itu"], [("tebal", "tipis"), ("mahal", "murah")]),   # baru/lama dibuang: bentrok
                                                                        # dgn nama benda ("novel baru")
    (["kota ini", "desa kami", "pasar pagi", "jalan raya itu", "kampung sebelah", "terminal lama",
      "alun-alun kota"], [("ramai", "sepi"), ("bersih", "kotor"), ("luas", "sempit"),
                          ("panas", "sejuk")]),
    (["gajah", "kuda", "sapi", "kambing", "kucing kampung", "anjing penjaga", "kelinci", "kerbau"],
     [("besar", "kecil"), ("cepat", "lambat"), ("galak", "jinak")]),
    (["sungai itu", "kolam renang ini", "danau di bukit", "sumur tua", "parit depan rumah"],
     [("dalam", "dangkal"), ("lebar", "sempit"), ("jernih", "keruh")]),
    (["soal nomor satu", "soal nomor tiga", "ujian matematika", "ujian bahasa", "tugas minggu ini",
      "latihan kemarin"], [("mudah", "sulit"), ("panjang", "pendek")]),
]

# negasi: (subjek, sifat, komplemen) -- "tidak X" SETARA "Y"
NEGASI = [
    (["pintu kamarku", "jendela dapur", "gerbang sekolah", "toko roti itu", "lemari es",
      "kotak surat", "pagar rumah Rina"], "terbuka", "tertutup"),
    (["lampu teras", "televisi di ruang tamu", "kipas angin", "komputer kantor", "lampu kamar mandi",
      "radio kakek"], "menyala", "mati"),
    (NAMA, "ingat nama penghuni barunya", "lupa nama penghuni barunya"),
    (NAMA, "ingat letak kuncinya", "lupa letak kuncinya"),
    (NAMA, "ingat kata sandi emailnya", "lupa kata sandi emailnya"),
    (NAMA, "ingat jalan pulang ke penginapan", "lupa jalan pulang ke penginapan"),
    (NAMA, "ingat janjinya minggu lalu", "lupa janjinya minggu lalu"),
    (NAMA, "hadir di rapat tadi", "absen di rapat tadi"),
    (NAMA, "hadir di kelas pagi ini", "absen di kelas pagi ini"),
    (NAMA, "hadir di latihan kemarin", "absen di latihan kemarin"),
    (NAMA, "lulus ujian menyetir", "gagal dalam ujian menyetir"),
    (NAMA, "lulus seleksi beasiswa", "gagal dalam seleksi beasiswa"),
    (NAMA, "menerima tawaran kerja itu", "menolak tawaran kerja itu"),
    (NAMA, "menerima undangan pesta itu", "menolak undangan pesta itu"),
    (NAMA, "mengizinkan adiknya ikut", "melarang adiknya ikut"),
    (NAMA, "mengizinkan temannya meminjam sepeda", "melarang temannya meminjam sepeda"),
    (NAMA, "setuju dengan usul ketua kelas", "menolak usul ketua kelas"),
    (NAMA, "masih tidur", "sudah bangun"),
    (NAMA, "sedang sehat", "sedang sakit"),
    (NAMA, "menang dalam lomba lari", "kalah dalam lomba lari"),
    (NAMA, "menang dalam pertandingan catur", "kalah dalam pertandingan catur"),
    (NAMA, "datang sendirian", "datang bersama teman"),
    (NAMA, "membayar tagihan listrik", "menunggak tagihan listrik"),
    (NAMA, "menyimpan surat itu", "membuang surat itu"),
    (["tim sekolah kami", "tim kampung", "kelompok Dimas", "regu merah"], "menang", "kalah"),
    (["jawaban Tika", "tebakan Andi", "hitungan kasir itu", "alamat di amplop"], "benar", "salah"),
    (["tanaman di pot itu", "ikan di akuarium", "pohon mangga tua", "bunga di teras"], "hidup", "mati"),
    (["pakaian di jemuran", "handuk mandiku", "sepatu olahraga Budi", "rambut Mira"], "basah", "kering"),
    (["gelas di meja", "botol minum Rina", "ember di kamar mandi", "kolam ikan"], "kosong", "berisi air"),
    (NAMA, "berkata jujur tentang nilainya", "berbohong tentang nilainya"),
    (["jam dinding", "mesin cuci", "jam tangan Andi", "lift gedung itu"], "berfungsi", "rusak"),
    (["kedua sepatu itu", "warna tas mereka", "jawaban kedua murid", "rumah mereka berdua"],
     "sama", "berbeda"),
]

# kuantor: kata benda jamak + tempat + predikat
# (benda, [tempat], [predikat])
KUANTOR = [
    ("murid", ["di kelas itu", "di sekolah ini", "di ruang musik"], ["sudah pulang", "membawa payung"]),
    ("kue", ["di meja", "di etalase", "di kotak itu"], ["sudah habis", "berisi cokelat"]),
    ("lampu", ["di jalan ini", "di rumah Rina", "di aula"], ["menyala", "sudah diganti"]),
    ("jendela", ["di rumah itu", "di kelas kami", "di lantai dua"], ["terbuka", "sudah dibersihkan"]),
    ("toko", ["di pasar", "di jalan ini", "di dekat stasiun"], ["buka hari ini", "menerima kartu debit"]),
    ("tamu", ["di pesta itu", "di acara tadi", "di ruang tunggu"], ["sudah datang", "membawa hadiah"]),
    ("buku", ["di rak itu", "di tas Budi", "di perpustakaan kecil itu"], ["sudah dibaca", "bersampul plastik"]),
    ("kursi", ["di aula", "di bus itu", "di ruang rapat"], ["terisi", "sudah diperbaiki"]),
    ("pintu", ["di gedung ini", "di rumah kakek", "di lorong itu"], ["terkunci", "dicat ulang"]),
    ("anak", ["di lapangan", "di taman bermain", "di kolam renang"], ["memakai topi", "sudah makan"]),
    ("pohon", ["di kebun kakek", "di halaman sekolah", "di pinggir jalan"], ["berbuah", "sudah ditebang"]),
    ("kucing", ["di rumah Rina", "di gang itu", "di penampungan"], ["sedang tidur", "sudah divaksin"]),
    ("pemain", ["di tim kami", "di lapangan", "di klub itu"], ["sudah siap", "memakai sepatu baru"]),
    ("sepeda", ["di parkiran", "di garasi", "di depan toko"], ["dikunci", "berwarna merah"]),
    ("peserta", ["di lomba itu", "di pelatihan ini", "di kelas menari"], ["mendapat hadiah", "sudah mendaftar"]),
    ("soal", ["di ujian tadi", "di buku latihan", "di lembar tugas"], ["sudah dijawab", "tentang pecahan"]),
    ("tiket", ["di loket", "di aplikasi", "di agen perjalanan"], ["sudah terjual", "masih berlaku"]),
    ("kamar", ["di hotel itu", "di asrama", "di rumah kos ini"], ["sudah dibersihkan", "memakai AC"]),
    ("tanaman", ["di halaman", "di pot teras", "di kebun sekolah"], ["sudah disiram", "berbunga"]),
    ("karyawan", ["di kantor itu", "di pabrik ini", "di toko roti"], ["setuju", "sudah menerima gaji"]),
    ("bus", ["di terminal", "di jalur ini", "di garasi dinas"], ["berangkat tepat waktu", "ber-AC"]),
    ("rumah", ["di gang ini", "di kompleks itu", "di desa kami"], ["punya pagar", "sudah dicat"]),
    ("telur", ["di keranjang", "di kulkas", "di dapur"], ["masih segar", "sudah pecah"]),
    ("jalan", ["di kota ini", "di kampung kami", "di dekat pasar"], ["sudah diaspal", "sering macet"]),
    ("guru", ["di sekolah itu", "di bimbel ini", "di kelas bahasa"], ["hadir hari ini", "memakai batik"]),
    ("mobil", ["di parkiran", "di bengkel", "di jalan tol"], ["sudah dicuci", "berwarna putih"]),
    ("ikan", ["di kolam", "di akuarium", "di ember itu"], ["masih hidup", "sudah diberi makan"]),
    ("kamera", ["di toko itu", "di lemari", "di studio"], ["masih berfungsi", "sudah diisi baterai"]),
    ("warga", ["di kampung ini", "di rukun tetangga kami", "di desa itu"], ["ikut kerja bakti", "sudah memilih"]),
    ("laptop", ["di lab komputer", "di kantor", "di kelas itu"], ["menyala", "sudah diperbarui"]),
]
BENTUK_KUANTOR = {
    "SEMUA": ["Semua {n} {t} {p}.", "Setiap {n} {t} {p}.", "{N} {t} semuanya {p}.",
              "Tidak ada {n} {t} yang tidak {p}."],
    # "Semua X tidak P" DIBUANG: bisa dibaca "tak satu pun" ATAU "tidak semua" -- label ambigu
    "TIDAK_ADA": ["Tidak ada {n} {t} yang {p}.", "Tak satu pun {n} {t} yang {p}.",
                  "{N} {t} tidak ada yang {p}."],
    "BEBERAPA": ["Beberapa {n} {t} {p}.", "Ada {n} {t} yang {p}.", "Sebagian {n} {t} {p}."],
    "TIDAK_SEMUA": ["Tidak semua {n} {t} {p}.", "Ada {n} {t} yang tidak {p}.",
                    "Hanya sebagian {n} {t} yang {p}."],
}


def kata(t):
    return re.findall(r"[a-z0-9]+", t.lower())


def jac(a, b):
    a, b = set(kata(a)), set(kata(b))
    return len(a & b) / float(len(a | b)) if a and b else 0.0


def kapital(s):
    s = " ".join(s.split())
    return s[:1].upper() + s[1:]


def kalimat(s):
    s = kapital(s.replace(" .", "."))
    return s if s.endswith(".") else s + "."


def rakit(rnd, s_opsi, k_opsi):
    """S & P: dua realisasi bentuk yang sama. K: realisasi bentuk lain paling mirip S. K2: sisanya."""
    s, p = rnd.sample(s_opsi, 2)
    k_urut = sorted(k_opsi, key=lambda x: -jac(x, s))
    k = k_urut[0]
    k2 = rnd.choice(k_urut[1:])
    return kalimat(s), kalimat(p), kalimat(k), kalimat(k2)


def peran(rnd):
    a, b = rnd.sample(NAMA + MAKHLUK, 2)
    akt, pas = rnd.choice(KERJA)
    t = rnd.choice(TEMPAT)
    def ragam(x, y):   # semua bermakna "x akt y"
        return [f"{x} {akt} {y} {t}", f"{y} {pas} {x} {t}", f"{y} {pas} oleh {x} {t}",
                f"yang {akt} {y} {t} adalah {x}"]
    return rakit(rnd, ragam(a, b), ragam(b, a))


def banding(rnd):
    kelas, sifat = rnd.choice(BANDING)
    a, b = rnd.sample(kelas, 2)
    x, y = rnd.choice(sifat)
    def ragam(p, q):   # semua bermakna "p lebih x dari q"
        return [f"{p} lebih {x} daripada {q}", f"{q} lebih {y} daripada {p}",
                f"{p} lebih {x} dibanding {q}", f"{q} kalah {x} dibanding {p}",
                f"{q} tidak se{x} {p}" if " " not in x else f"{q} lebih {y} dibanding {p}"]
    return rakit(rnd, ragam(a, b), ragam(b, a))


def negasi(rnd):
    subjek, x, y = rnd.choice(NEGASI)
    s = rnd.choice(subjek)
    positif = [f"{s} {x}", f"{s} tidak {y}"]       # makna: X
    negatif = [f"{s} tidak {x}", f"{s} {y}"]       # makna: bukan X
    if rnd.random() < 0.5:
        positif, negatif = negatif, positif
    # hanya 2 realisasi per bentuk -> S/P dan K/K2 pasti berbeda satu sama lain
    s1, p1 = rnd.sample(positif, 2)
    k1 = max(negatif, key=lambda z: jac(z, s1))
    k2 = [z for z in negatif if z != k1][0]
    return kalimat(s1), kalimat(p1), kalimat(k1), kalimat(k2)


# BEBERAPA lawan TIDAK_SEMUA TIDAK dipasangkan: secara logika beda, tapi dalam obrolan
# "sebagian sudah pulang" hampir selalu berarti "tidak semua" (implikatur) -- label goyah.
PASANGAN_KUANTOR = [(a, b) for a in BENTUK_KUANTOR for b in BENTUK_KUANTOR
                    if a != b and {a, b} != {"BEBERAPA", "TIDAK_SEMUA"}]


def kuantor(rnd):
    n, ts, ps = rnd.choice(KUANTOR)
    t, p = rnd.choice(ts), rnd.choice(ps)
    f1, f2 = rnd.choice(PASANGAN_KUANTOR)
    isi = lambda f: [r.format(n=n, N=n, t=t, p=p).replace("tidak sudah", "belum")
                     for r in BENTUK_KUANTOR[f]]
    return rakit(rnd, isi(f1), isi(f2))


PEMBUAT = {"peran": peran, "banding": banding, "negasi": negasi, "kuantor": kuantor}
TAHAN = re.compile(r"\b(sebelum|sesudah|setelah|kemudian)\b")


def main():
    # penyaring yang SAMA dengan batch Claude (termasuk penahanan waktu/relasi)
    sys.path.insert(0, os.path.abspath(os.path.join(DIR, "..")))
    from hasilkan_makna import saring
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    rnd = random.Random(2609)
    lihat, tulis, tolak = set(), collections.Counter(), collections.Counter()
    with io.open(KELUAR, "w", encoding="utf-8") as f:
        f.write("kategori\tS\tP\tK\tK2\n")
        for kat, fn in PEMBUAT.items():
            coba = 0
            while tulis[kat] < n and coba < n * 20:
                coba += 1
                b = fn(rnd)
                if len(set(" ".join(kata(x)) for x in b)) < 4 or b[0] in lihat:
                    continue
                assert not any(TAHAN.search(x.lower()) for x in b)
                lihat.add(b[0])
                alasan = saring(*b)
                # Dua aturan ini DETEKTOR kesalahan LLM ("K ternyata bukan kembaran"). Label templat
                # benar oleh konstruksi, jadi keduanya tak dipakai di sini -- kalau dipakai, parafrase
                # sah seperti Semua<->Setiap ikut terbuang (kuantor jatuh ke 1.126).
                if alasan in ("P_tidak_lebih_beda", "K2_sama_dengan_K"):
                    alasan = None
                if alasan:
                    tolak[(kat, alasan)] += 1
                    continue
                f.write(kat + "\t" + "\t".join(b) + "\n")
                tulis[kat] += 1
    print("ditulis: %s %s" % (KELUAR, dict(tulis)))
    print("ditolak penyaring: %s" % dict(tolak.most_common()))
    rows = [r.split("\t") for r in io.open(KELUAR, encoding="utf-8").read().splitlines()[1:]]
    for kat in PEMBUAT:
        sub = [r for r in rows if r[0] == kat]
        print("%-8s jac(P,S) %.2f | jac(K,S) %.2f | jac(K2,S) %.2f   contoh: %s | %s | %s | %s" % (
            kat, sum(jac(r[2], r[1]) for r in sub) / len(sub), sum(jac(r[3], r[1]) for r in sub) / len(sub),
            sum(jac(r[4], r[1]) for r in sub) / len(sub), *random.Random(1).choice(sub)[1:]))


if __name__ == "__main__":
    main()
