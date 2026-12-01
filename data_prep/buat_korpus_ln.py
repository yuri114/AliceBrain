"""Mengekstrak light novel terjemahan Indonesia (G:\\LN) menjadi potongan korpus prosa.

KENAPA BAHAN INI BERHARGA
-------------------------
Wikipedia dan berita sama-sama ekspositoris. Light novel adalah satu-satunya sumber
PROSA NARATIF BERDIALOG yang tersedia -- dan dialognya punya narasi di sekitarnya yang
menyediakan rujukan. Di situlah bedanya dari subtitle: "Lihat itu!" di novel diikuti
kalimat yang menjelaskan apa "itu"; di subtitle penjelasannya ada di layar, tidak pernah
di teks. Itu persis cacat yang membuat korpus subtitle berlubang.

Catatan kejujuran: kepadatan deiksis TIDAK bisa dipakai membuktikan ini. LN terukur ~3,35
per 100 kata, dekat subtitle (3,96) dan jauh di atas Wikipedia (1,22) -- angka itu tidak
membedakan rujukan yang bisa dipulihkan dari yang tidak. Alasan memakai LN bersandar pada
sifat mediumnya, bukan pada angka tersebut.

Register juga bukan alasannya: LN terukur 0,20 partikel santai per 100 kata, setara subtitle,
masih 40x di bawah Alice (8,62). Tidak ada korpus yang mendekati cara Alice bicara; register
datang dari fine-tuning tahap 2.

VOLUME
------
68 PDF, 20.236 halaman, taksiran ~23 MB teks sesudah watermark dibuang. EPUB SENGAJA
DILEWATI: seluruh 16 berkas EPUB ada di folder Tearmoon Empire dan isinya bahasa Inggris
(terukur 23,5% kata Inggris, 0% Indonesia).

WATERMARK -- BAGIAN PALING PENTING
----------------------------------
Tiap grup penerjemah menempelkan kredit di SETIAP halaman, dengan gaya berbeda-beda
(sebagian dengan huruf berspasi seperti "P a g e 1 | 244"). Kalau dibiarkan, ia jadi
kalimat paling sering di seluruh korpus dan model akan belajar menuliskannya.

Dibuang dengan DUA cara yang saling menutupi:
  1. berbasis FREKUENSI -- baris yang muncul di lebih dari 25% halaman sebuah berkas itu
     menurut definisi header/footer, apa pun bunyinya. Ini menangkap watermark yang tidak
     pernah saya lihat.
  2. berbasis POLA -- huruf berspasi, nomor halaman, kata disclaimer. Menangkap yang
     muncul tidak di semua halaman sehingga lolos dari cara pertama.
Hasilnya diverifikasi: pola watermark dihitung ulang di keluaran akhir dan harus NOL,
disiplin yang sama dengan penanda >> / << di korpus dialog.

PARAGRAF
--------
Teks diambil sebagai BLOK (`get_text("blocks")`), bukan baris. PyMuPDF sudah mengelompokkan
blok mendekati paragraf, jadi baris di dalamnya tinggal disambung. Mengambil per baris akan
memotong paragraf di tengah kalimat -- dan itu juga yang membuat probe awal membaca "0%
baris dialog" di dua judul: tanda kutif pembuka tidak lagi berada di awal baris.

VALIDASI DIPISAH PER BERKAS, BUKAN PER POTONGAN
------------------------------------------------
Beda dari sumber lain. Kalau val diambil acak per potongan, potongan validasi berasal dari
novel yang sama dengan potongan latih -- nama tokoh, istilah, dan gaya penerjemahnya sudah
dilihat model, jadi angkanya terlalu bagus. Maka yang ditahan adalah VOLUME UTUH.

CARA PAKAI
----------
    python buat_korpus_ln.py                 # olah semua, tulis ke data/_prosa_ln_*.txt
    python buat_korpus_ln.py --terbatas 4    # uji cepat dengan 4 berkas
    python buat_korpus_ln.py --akar D:/LN    # kalau foldernya pindah
"""
import argparse
import hashlib
import random
import io
import json
import os
import re
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
os.chdir(SCRIPT_DIR)

from buat_korpus_sederhana import HURUF_ID, KATA_EN, KATA_ID   # noqa: E402

DATA = "../data"
KELUAR_TRAIN = os.path.join(DATA, "_prosa_ln_train.txt")
KELUAR_VAL = os.path.join(DATA, "_prosa_ln_val.txt")
PATH_STATE = os.path.join(DATA, ".prosa_state.json")
NAMA_SUMBER = "lightnovel"

# 1 dari 34 berkas ditahan -> ~2 volume dari 68, diambil dari judul yang berbeda.
VAL_TIAP_BERKAS = 34

AMBANG_HEADER = 0.25    # baris yang muncul di >25% halaman = header/footer, dibuang
TARGET_POTONG = 4000    # ukuran potongan; seq_len 128 token, jadi ini sudah jauh lebih
MIN_POTONG = 600        # panjang dari yang bisa dimanfaatkan satu contoh latih

POLA_WATERMARK = [
    re.compile(r"^(?:\S\s){5,}\S?$"),                       # h u r u f  b e r s p a s i
    re.compile(r"translated\s*by|kang\s*tl|kaori|miru\s*novel|csnov|"
               r"just\s*light\s*novels|^\s*p\s*a\s*g\s*e\b|novelringan|sakuranovel|"
               r"indowebnovel|^\s*tl\s*[:_-]|^\s*ed\s*[:_-]|^\s*pr\s*[:_-]", re.I),
    re.compile(r"^\s*[\d ivxlIVXL|/-]{1,14}\s*$"),          # nomor halaman / romawi
    re.compile(r"dilarang keras|disclaimer|memperjual|mengomersialkan|tanpa izin|"
               r"hasil terjemahan ini|dukung penulis", re.I),
    re.compile(r"^\s*https?://|www\.", re.I),
]
SPASI = re.compile(r"[ \t]+")
KATA = re.compile(r"[A-Za-z']+")
AKHIR_KALIMAT = re.compile(r'[.!?\u2026]["\u201d\u300d\u2019]?\s*$')


ANGKA = re.compile(r"\d+")


def bahasa_indonesia(paragraf):
    """Putuskan bahasa sebuah DOKUMEN dengan membandingkan dua sisi, bukan satu ambang.

    `berbahasa_inggris` milik korpus subtitle TIDAK memadai di sini, dan itu terbukti
    bukan dugaan: ia menuntut rasio kata Inggris >= 0,25 sementara EPUB Tearmoon Empire
    terukur 0,233-0,235 -- di bawah garis, sehingga 11 dari 16 berkas berbahasa Inggris
    lolos dan menyumbang ~9,5 MB teks Inggris ke korpus Indonesia. Ia juga menuntut kata
    Indonesia NOL, syarat yang masuk akal untuk satu baris subtitle pendek tapi rapuh
    untuk dokumen panjang.

    Fungsi itu TIDAK diubah -- ia dipakai bersama builder korpus subtitle, dan menggeser
    ambangnya akan mengubah korpus itu diam-diam.

    Di tingkat dokumen sinyalnya jauh lebih kuat, jadi cukup bandingkan langsung: LN
    Indonesia terukur ID 21-32% lawan EN 0-0,5%; EPUB Inggris terukur EN ~23% lawan
    ID 0%. Jaraknya lebar, tidak perlu ambang halus.

    Sampel diambil dari TENGAH dokumen: bagian depan light novel itu sampul, daftar isi,
    dan disclaimer -- tidak mewakili bahasa isinya.
    """
    if not paragraf:
        return False
    a = len(paragraf) // 4
    b = max(a + 1, (len(paragraf) * 3) // 4)
    contoh = " ".join(paragraf[a:b])[:20000]
    k = re.findall(r"[a-z']+", contoh.lower())
    if len(k) < 200:
        contoh = " ".join(paragraf)[:20000]
        k = re.findall(r"[a-z']+", contoh.lower())
    if len(k) < 50:
        return False
    en = sum(1 for w in k if w in KATA_EN)
    idn = sum(1 for w in k if w in KATA_ID)
    return idn > en


def kunci_baris(b):
    """Kunci untuk menghitung frekuensi baris, dengan ANGKA dinormalkan.

    Tanpa ini, penyaring frekuensi lumpuh: watermark yang sering dipakai berbunyi
    "Translated By N-Chan 1", "... 2", "... 3" -- nomor halaman menempel sehingga tiap
    baris unik dan tidak pernah terhitung berulang. Terbukti langsung di uji 4 berkas:
    nol pola terdeteksi padahal watermark jelas ada di tiap halaman (yang menyelamatkan
    saat itu cuma penyaring berbasis pola).

    Dengan angka diganti '#', ketiganya jatuh ke kunci yang sama dan langsung ketahuan
    sebagai header -- termasuk watermark yang polanya belum pernah saya lihat.
    """
    return ANGKA.sub("#", b.strip())


def baris_watermark(b):
    b = b.strip()
    if not b:
        return True
    return any(p.search(b) for p in POLA_WATERMARK)


def halaman_blok(doc, i):
    """Blok teks satu halaman, tiap blok sudah mendekati satu paragraf."""
    keluar = []
    for blok in doc[i].get_text("blocks"):
        if len(blok) < 5 or (len(blok) > 6 and blok[6] != 0):
            continue                      # bukan blok teks (gambar)
        keluar.append(blok[4])
    return keluar


def halaman_dari_pdf(path):
    """-> daftar halaman, tiap halaman berisi daftar blok teks."""
    import fitz
    doc = fitz.open(path)
    halaman = []
    for i in range(doc.page_count):
        try:
            halaman.append(halaman_blok(doc, i))
        except Exception:
            halaman.append([])
    doc.close()
    return halaman


def halaman_dari_epub(path):
    """Sama bentuknya dengan versi PDF, supaya sisa alurnya tidak perlu tahu bedanya.

    EPUB itu ZIP berisi XHTML, jadi tidak butuh pustaka khusus. Tiap berkas XHTML
    diperlakukan sebagai satu 'halaman', dan tiap <p> sebagai satu blok -- ini bahkan
    lebih rapi daripada PDF, karena paragrafnya sudah ditandai penulisnya sendiri
    alih-alih ditebak dari tata letak."""
    import zipfile
    from bs4 import BeautifulSoup
    halaman = []
    with zipfile.ZipFile(path) as z:
        nama = sorted(n for n in z.namelist()
                      if n.lower().endswith((".xhtml", ".html", ".htm")))
        for n in nama:
            try:
                sup = BeautifulSoup(z.read(n), "html.parser")
            except Exception:
                continue
            for t in sup(["script", "style"]):
                t.decompose()
            blok = [p.get_text(" ").strip() for p in sup.find_all(["p", "div"])]
            blok = [b for b in blok if b]
            if not blok:                      # dokumen tanpa <p>: ambil seluruh teksnya
                t = sup.get_text("\n").strip()
                blok = [t] if t else []
            if blok:
                halaman.append(blok)
    return halaman


def sambung_baris(blok):
    """Sambung baris di dalam satu blok jadi paragraf utuh.

    Baris di PDF dipotong oleh lebar halaman, bukan oleh akhir kalimat. Kata yang
    terpenggal tanda hubung disambung tanpa spasi; sisanya disambung dengan spasi."""
    baris = [b.strip() for b in blok.split("\n") if b.strip()]
    baris = [b for b in baris if not baris_watermark(b)]
    if not baris:
        return ""
    hasil = baris[0]
    for b in baris[1:]:
        if hasil.endswith("-"):
            hasil = hasil[:-1] + b
        else:
            hasil += " " + b
    hasil = SPASI.sub(" ", hasil).strip()
    # Diperiksa LAGI sesudah disambung: frasa watermark yang terpotong di ujung baris
    # ("...Dilarang" / "keras untuk...") tidak cocok pola apa pun saat masih terpisah,
    # lalu terbentuk utuh setelah penyambungan. Terbukti di ekstraksi penuh pertama --
    # satu frasa disclaimer lolos ke keluaran justru lewat celah ini.
    if baris_watermark(hasil):
        return ""
    return hasil


def olah_berkas(path, laporan):
    # Jenis berkas menentukan CARA membaca, bukan boleh-tidaknya dipakai. Bahasa diputuskan
    # oleh pemeriksaan isi di bawah, bukan oleh ekstensi -- versi pertama skrip ini melewati
    # semua EPUB karena 16 EPUB yang kebetulan ada isinya bahasa Inggris, dan itu akan
    # membuang EPUB berbahasa Indonesia yang masuk belakangan tanpa pernah dilihat isinya.
    try:
        if path.lower().endswith(".epub"):
            semua_hal = halaman_dari_epub(path)
        else:
            semua_hal = halaman_dari_pdf(path)
    except Exception as e:
        laporan["gagal"].append((os.path.basename(path), str(e)[:60]))
        return []

    n_hal = len(semua_hal)
    # --- lintasan 1: cari baris yang berulang di banyak halaman (header/footer) ---
    hitung = {}
    for blok in semua_hal:
        unik = set()
        for b in blok:
            for baris in b.split("\n"):
                baris = baris.strip()
                if 0 < len(baris) <= 120:
                    unik.add(kunci_baris(baris))
        for baris in unik:
            hitung[baris] = hitung.get(baris, 0) + 1
    sering = {b for b, c in hitung.items() if c > max(3, n_hal * AMBANG_HEADER)}
    laporan["header_dibuang"] += len(sering)

    # --- lintasan 2: rakit paragraf ---
    paragraf = []
    for blok in semua_hal:
        for b in blok:
            # Dibandingkan lewat kunci ternormalkan yang SAMA dengan lintasan 1 --
            # kalau di sini memakai baris mentah, tidak akan pernah cocok.
            baris_bersih = "\n".join(x for x in b.split("\n")
                                     if kunci_baris(x) not in sering)
            p = sambung_baris(baris_bersih)
            if len(p) >= 40:
                paragraf.append(p)

    if not paragraf:
        laporan["tanpa_teks"].append(os.path.basename(path))
        return []

    if not bahasa_indonesia(paragraf):
        laporan["inggris"].append(os.path.basename(path))
        return []

    # --- lintasan 3: gabungkan paragraf jadi potongan seukuran wajar ---
    potongan, kini = [], ""
    for p in paragraf:
        if kini and len(kini) + len(p) + 1 > TARGET_POTONG:
            potongan.append(kini)
            kini = p
        else:
            kini = (kini + "\n" + p) if kini else p
    if kini:
        potongan.append(kini)

    bagus = []
    for t in potongan:
        if len(t) < MIN_POTONG:
            continue
        if len(HURUF_ID.findall(t)) / len(t) < 0.60:
            continue
        bagus.append(t)
    laporan["halaman"] += n_hal
    return bagus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--akar", default="G:/LN")
    ap.add_argument("--terbatas", type=int, default=0, help="olah N berkas saja (uji)")
    # --- argumen di bawah ditambahkan 13 Sep 2026 untuk UJI UKURAN DUNIA ---
    #     Hipotesis TinyStories: model <10 juta parameter bisa koheren ASAL dunianya kecil
    #     dan konsisten. Di proyek ini hipotesis itu "diuji" dengan OpenSubtitles -- yang
    #     menangkap "kalimat pendek" tapi BUKAN "dunia kecil" (ribuan film, ribuan dunia
    #     tak berhubungan). Korpus LN malah memperburuknya: 297 volume, ratusan tokoh.
    #
    #     Uji yang benar: SATU seri lawan BANYAK seri, jumlah token DISAMAKAN.
    #       --keluar-train/--keluar-val : supaya dua arm tidak saling menimpa
    #       --kecuali                   : mengeluarkan seri yang dipakai arm satu-dunia
    #       --porsi                     : ambil sebagian paragraf saja (deterministik),
    #                                     supaya arm banyak-dunia bisa disamakan ukurannya
    #                                     SAMBIL tetap tersebar ke ratusan volume -- bukan
    #                                     memotong beberapa volume pertama saja
    ap.add_argument("--keluar-train", default=KELUAR_TRAIN)
    ap.add_argument("--keluar-val", default=KELUAR_VAL)
    ap.add_argument("--kecuali", action="append", default=[],
                    help="lewati berkas yang path-nya memuat teks ini (boleh berulang)")
    ap.add_argument("--porsi", type=float, default=1.0,
                    help="simpan sekian bagian paragraf (0-1), deterministik")
    a = ap.parse_args()
    if not (0 < a.porsi <= 1.0):
        raise SystemExit("--porsi harus di antara 0 dan 1")

    pdf = []
    for dirpath, _, files in os.walk(a.akar):
        for f in sorted(files):
            if f.lower().endswith((".pdf", ".epub")):
                jalur = os.path.join(dirpath, f)
                if any(k.lower() in jalur.lower() for k in a.kecuali):
                    continue
                pdf.append(jalur)
    pdf.sort()
    if a.terbatas:
        pdf = pdf[:a.terbatas]
    if not pdf:
        raise SystemExit("tidak ada PDF/EPUB di %s" % a.akar)
    n_epub = sum(1 for p in pdf if p.lower().endswith(".epub"))
    print("%d berkas akan diolah (%d PDF, %d EPUB).\n"
          % (len(pdf), len(pdf) - n_epub, n_epub))

    # Volume yang ditahan dipilih dengan MEMERINGKAT hash, bukan dengan `hash % 34 == 0`.
    # Cara modulo terlihat setara tapi tidak menjamin apa pun: di 68 berkas nyata ia
    # memilih NOL berkas (peluangnya ~13%, dan itulah yang terjadi), sehingga korpus ini
    # tidak punya data validasi sama sekali. Memeringkat tetap deterministik -- berkas
    # yang sama selalu terpilih -- tapi jumlahnya dijamin.
    n_val_berkas = max(2, len(pdf) // VAL_TIAP_BERKAS)
    urut = sorted(pdf, key=lambda p: hashlib.sha1(
        os.path.basename(p).encode("utf-8")).hexdigest())
    set_val = set(urut[:n_val_berkas])
    print("Ditahan untuk validasi (%d volume utuh):" % n_val_berkas)
    for p in urut[:n_val_berkas]:
        print("   %s" % os.path.basename(p)[:64])
    print()

    laporan = {"gagal": [], "tanpa_teks": [], "inggris": [], "halaman": 0,
               "header_dibuang": 0}
    ft = io.open(a.keluar_train, "w", encoding="utf-8", newline="\n")
    fv = io.open(a.keluar_val, "w", encoding="utf-8", newline="\n")
    lihat = set()
    # Pengambilan sebagian memakai RNG BER-SEED TETAP, bukan hash paragraf: hash memilih
    # paragraf yang sama untuk porsi berapa pun, jadi dua ukuran berbeda tidak akan
    # menjadi dua sampel acak yang berdiri sendiri.
    acak = random.Random(20260913)
    n_train = n_val = b_train = b_val = 0
    n_duplikat = 0
    berkas_val = []
    t0 = time.time()

    try:
        for idx, p in enumerate(pdf, 1):
            nama = os.path.basename(p)
            # Volume UTUH ditahan, bukan potongan acak -- lihat catatan di kepala berkas.
            ke_val = p in set_val
            potongan = olah_berkas(p, laporan)
            if ke_val and potongan:
                berkas_val.append(nama)
            for t in potongan:
                h = hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]
                if h in lihat:
                    n_duplikat += 1
                    continue
                lihat.add(h)
                if a.porsi < 1.0 and acak.random() >= a.porsi:
                    continue
                b = len(t.encode("utf-8")) + 2
                if ke_val:
                    fv.write(t + "\n\n"); n_val += 1; b_val += b
                else:
                    ft.write(t + "\n\n"); n_train += 1; b_train += b
            if idx % 10 == 0 or idx == len(pdf):
                print("  %3d/%d berkas  train %.1f MB (%d potong)  val %.1f MB  %.0f dtk"
                      % (idx, len(pdf), b_train / 1048576, n_train,
                         b_val / 1048576, time.time() - t0), flush=True)
    finally:
        ft.close(); fv.close()

    print("\n--- HASIL ---")
    print("  halaman diproses  : %d" % laporan["halaman"])
    print("  train             : %.1f MB, %d potongan" % (b_train / 1048576, n_train))
    print("  val (volume utuh) : %.1f MB, %d potongan -- %s"
          % (b_val / 1048576, n_val, ", ".join(x[:34] for x in berkas_val) or "tidak ada"))
    print("  potongan duplikat : %d dibuang" % n_duplikat)
    print("  baris header/footer dibuang: %d pola" % laporan["header_dibuang"])
    for label, isi in (("GAGAL dibuka", laporan["gagal"]),
                       ("tanpa lapisan teks", laporan["tanpa_teks"]),
                       ("terdeteksi Inggris", laporan["inggris"])):
        if isi:
            print("  %s: %d -> %s" % (label, len(isi),
                                      ", ".join(str(x)[:40] for x in isi[:4])))

    # --- verifikasi: watermark harus NOL di keluaran ---
    print("\n--- VERIFIKASI watermark di keluaran akhir ---")
    uji = ["Translated By", "Kang TL", "Kaori", "Miru Novel", "CSNov",
           "P a g e", "DISCLAIMER", "Dilarang keras"]
    total_sisa = 0
    for path in (KELUAR_TRAIN, KELUAR_VAL):
        if not os.path.exists(path):
            continue
        isi = io.open(path, encoding="utf-8").read()
        for u in uji:
            c = isi.count(u)
            if c:
                print("  SISA di %s: %r muncul %d kali" % (os.path.basename(path), u, c))
                total_sisa += c
    print("  %s" % ("BERSIH -- nol kemunculan" if total_sisa == 0
                    else "MASIH ADA %d kemunculan, pola perlu ditambah" % total_sisa))

    # --- catat ke state bersama supaya `buat_korpus_prosa.py --status` ikut melihatnya ---
    try:
        s = {}
        if os.path.exists(PATH_STATE):
            s = json.load(io.open(PATH_STATE, encoding="utf-8"))
        s.setdefault("byte", {})[NAMA_SUMBER] = b_train + b_val
        s.setdefault("dok", {})[NAMA_SUMBER] = n_train + n_val
        json.dump(s, io.open(PATH_STATE, "w", encoding="utf-8"), indent=1)
        print("\nState diperbarui: %s = %.1f MB" % (NAMA_SUMBER,
                                                    (b_train + b_val) / 1048576))
    except Exception as e:
        print("\n(gagal memperbarui state: %s)" % str(e)[:60])


if __name__ == "__main__":
    main()
