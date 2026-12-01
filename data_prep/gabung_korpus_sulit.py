"""Data latih dengan PENGECOH SULIT (hard negatives). Berkas ujian TIDAK disentuh.

KENAPA ADA
----------
Patokan tumpang-tindih token di ujian adalah 46,4% dari acak 33,3%. Artinya hampir separuh
blok bisa diselesaikan HANYA dengan mencocokkan kata -- karena pengecohnya diambil ACAK dari
kolam, jadi topiknya biasanya jauh berbeda dan gampang dikesampingkan.

Akibatnya model dilatih membedakan TOPIK, bukan MAKNA. Itu sejalan dengan semua yang terukur
21-23 Sep: batang yang bahasanya jauh lebih baik (ppl 23,9 -> 17,4, kata karangan 13% -> 7%)
memberi NOL di hilir (p=0,902). Yang kurang bukan bahasanya -- yang kurang adalah TEKANAN
untuk membedakan dua jawaban yang mirip.

UJIAN SENGAJA TIDAK DIUBAH
--------------------------
Kalau ujiannya juga dipersulit, angkanya berhenti sebanding dengan penggaris 46,4% / 64,7%
yang dibangun tiga hari ini, dan seluruh riwayat itu jadi tidak bisa dipakai membandingkan.
Jadi: LATIH di soal sulit, UJI di soal yang sama seperti selalu. Berkas ini hanya menulis
data latih baru.

APA YANG MEMBUAT SEBUAH PENGECOH "SULIT" -- dan kenapa dua sisi, bukan satu
---------------------------------------------------------------------------
Jalan pintas yang mau dimatikan adalah "pilih kandidat yang paling banyak berbagi kata
dengan kueri". Jadi pengecoh sulit = tumpang-tindih dengan KUERI yang TINGGI, supaya jalan
pintas itu menunjuk ke jawaban yang salah.

TAPI kriteria itu saja berbahaya. Kandidat yang sangat mirip dengan JAWABAN BENAR besar
kemungkinan juga jawaban yang sah -- parafrasa. Melabelinya "salah" mengajari model bahwa
jawaban benar itu salah, dan itu lebih merusak daripada pengecoh mudah. Ini masalah
false-negative yang dikenal di literatur retrieval.

Jadi kriterianya DUA SISI:
    tinggi  tumpang-tindih dengan KUERI      -> mematikan jalan pintas leksikal
    rendah  tumpang-tindih dengan JAWABAN    -> menghindari parafrasa jawaban benar

PENGECOH TETAP DARI KOLAM SUMBERNYA SENDIRI (aturan dari gabung_korpus.py): XPersona
terjemahan mesin dan teks generasi punya gaya berbeda, jadi kolam campur akan membuat blok
bisa diselesaikan dengan mencocokkan GAYA, bukan makna.

SKOR: penjumlahan IDF kata yang dibagi -- BM25 sederhana tanpa model, murni CPU. Kata yang
sangat umum ("saya", "yang", "di") ber-IDF rendah jadi hampir tidak menyumbang; yang
menentukan adalah kata yang jarang, dan itu memang yang membawa topik.

Pakai: python gabung_korpus_sulit.py
Lalu : ./dump_cocok.exe data/train_gabungan_sulit.txt data/vocab_cerita.bpe \
           data/gabungan_sulit_train.bin
"""
import collections
import io
import json
import math
import os
import random
import re

DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
SUMBER_XP = os.path.join(DIR, "xpersona", "Id_persona_train_corrected.json")
UJI_XP = os.path.join(DIR, "xpersona", "Id_persona_split_test_human_annotated.json")
DEV_XP = os.path.join(DIR, "xpersona", "Id_persona_split_valid_human_annotated.json")
GENERASI = os.path.join(DATA, "gen_gabungan.txt")
KELUAR = os.path.join(DATA, "train_gabungan_sulit.txt")
PLACEHOLDER = re.compile(r"__[A-Z_]+__")

N_KANDIDAT = 3
AMBANG_PARAFRASA = 0.5   # tumpang-tindih Jaccard dengan jawaban benar; di atas ini dibuang
TOP_N = 12               # ambil 2 pengecoh dari 12 teratas, supaya tidak seragam
MAKS_POSTING = 4000      # kata yang muncul lebih sering dari ini dilewati saat mencari


def kata(t):
    return re.findall(r"[a-z0-9]+", t.lower())


def muat_xpersona(path):
    d = json.load(io.open(path, encoding="utf-8"))
    out = []
    for dl in d:
        for t in dl.get("dialogue", []):
            if isinstance(t, list) and len(t) == 2:
                q, a = t[0].strip(), t[1].strip()
                if q and a and not PLACEHOLDER.search(q) and not PLACEHOLDER.search(a):
                    out.append((q, a))
    return out


def muat_teks(path):
    out = []
    for b in io.open(path, encoding="utf-8", errors="replace").read().split("\n\n"):
        x = [t for t in b.strip().split("\n") if t.strip()]
        if len(x) >= 2 and x[0].startswith(">> ") and x[1].startswith("<< "):
            out.append((x[0][3:].strip(), x[1][3:].strip()))
    return out


def bangun_indeks(kolam):
    """Indeks terbalik kata -> daftar indeks jawaban, plus IDF per kata."""
    tok = [set(kata(a)) for a in kolam]
    df = collections.Counter()
    for s in tok:
        df.update(s)
    n = len(kolam)
    idf = {w: math.log(1.0 + n / (1.0 + c)) for w, c in df.items()}
    inv = collections.defaultdict(list)
    for i, s in enumerate(tok):
        for w in s:
            if df[w] <= MAKS_POSTING:      # kata super-umum tidak berguna untuk mencari
                inv[w].append(i)
    return tok, idf, inv


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def pengecoh_sulit(q_set, a_set, idx_benar, kolam, tok, idf, inv, rnd, pakai):
    """Pengecoh dengan PERINGKAT tumpang-tindih jawaban benar dikendalikan.

    Versi pertama berkas ini hanya mengambil kandidat ber-tumpang-tindih TERTINGGI, dan
    hasilnya patokan leksikal jatuh dari 46,4% ke 2,8%. Itu BUKAN perbaikan: jalan pintas
    tidak mati, ia TERBALIK. Model bisa belajar "pilih yang kata-bersamanya paling SEDIKIT"
    dan menang 97% di data latih, lalu hancur di ujian yang tumpang-tindihnya 46,4%
    prediktif. Mengganti satu jalan pintas dengan jalan pintas arah lain sama saja.

    Yang benar: buat tumpang-tindih TIDAK INFORMATIF, yaitu peringkat jawaban benar
    tersebar rata di antara 3 kandidat -- sehingga menebak lewat kata-bersama memberi tepat
    1/3, sama dengan menebak acak.

        peringkat 2 (jawaban benar paling RENDAH) -> dua pengecoh ber-tumpang-tindih TINGGI
        peringkat 1 (di tengah)                   -> satu tinggi, satu rendah
        peringkat 0 (paling TINGGI)               -> dua pengecoh rendah

    Dua dari tiga blok tetap memuat setidaknya satu pengecoh sulit, jadi tekanan untuk
    membedakan makna tetap ada -- yang hilang cuma kemungkinan menebak dari jumlah kata.
    """
    ov_benar = len(q_set & a_set)

    # Kolam TINGGI: tumpang-tindih kueri di atas jawaban benar, dan bukan parafrasanya.
    skor = collections.defaultdict(float)
    for w in q_set:
        for i in inv.get(w, ()):
            if i != idx_benar:
                skor[i] += idf[w]
    tinggi = []
    for i, _ in sorted(skor.items(), key=lambda x: -x[1]):
        if jaccard(tok[i], a_set) > AMBANG_PARAFRASA:
            continue                        # kemungkinan jawaban sah juga -- jangan dipakai
        if len(q_set & tok[i]) > ov_benar:  # HARUS ketat, seri merusak peringkat
            tinggi.append(i)
        if len(tinggi) >= TOP_N:
            break

    # Kolam RENDAH: diambil acak, disyaratkan ketat di bawah jawaban benar.
    #
    # KECUALI kalau ov_benar == 0: tidak ada kandidat yang bisa di bawah nol, jadi
    # peringkat 0 mustahil dan blok itu selalu jatuh ke peringkat 1 atau 2. Bias itulah
    # yang menyisakan 24% alih-alih 33% di versi sebelumnya. Untuk blok tersebut dipakai
    # kandidat ber-ov NOL juga: ketiganya seri, argmax jadi sewenang-wenang, dan itu
    # memang persis arti "tidak informatif".
    batas_rendah = (lambda ov: ov == 0) if ov_benar == 0 else (lambda ov: ov < ov_benar)
    rendah = []
    for _ in range(80):
        if len(rendah) >= 4:
            break
        i = rnd.randrange(len(kolam))
        if i == idx_benar or i in rendah:
            continue
        if batas_rendah(len(q_set & tok[i])) and jaccard(tok[i], a_set) <= AMBANG_PARAFRASA:
            rendah.append(i)

    # Peringkat sasaran dipilih dengan PENYEIMBANG, bukan diacak.
    #
    # Versi acak memberi TERENDAH 41,4% (acak 33,3%) -- masih +8 poin yang bisa
    # dieksploitasi, cuma arahnya berlawanan dari semula. Penyebabnya bias KELAYAKAN, bukan
    # bias undian: kolam `tinggi` hampir selalu bisa diisi, kolam `rendah` tidak, jadi
    # setiap kali peringkat 0 mustahil blok itu jatuh ke peringkat 2 dan peringkat 2 jadi
    # terlalu sering. Mengacak urutan tidak memperbaiki itu, karena yang miring adalah
    # ketersediaannya.
    #
    # Jadi di antara peringkat yang LAYAK, dipilih yang paling jarang terpakai sejauh ini.
    # Blok yang terpaksa ke peringkat 2 akan dikompensasi blok berikutnya yang bisa memberi
    # peringkat 0, dan sebarannya kembali rata tanpa membuang satu blok pun.
    # Penyeimbang bekerja pada SUMBANGAN, bukan pada peringkat nominal.
    #
    # Menyeimbangkan peringkat saja sudah dicoba: sebarannya jadi rata sempurna
    # ([38385, 38384, 38384]) tapi patokannya tetap 25,9% / 42,9%. Sebabnya blok ber-ov_benar
    # = 0: kandidat "rendah" di situ juga ov = 0, jadi KETIGANYA SERI dan argmax/argmin jadi
    # sewenang-wenang. Blok itu menyumbang 1/3 ke TERTINGGI, bukan 1 -- sementara peringkat 2
    # tetap menyumbang penuh ke TERENDAH. Peringkat rata tidak berarti sumbangan rata.
    #
    # Jadi tiap pilihan dilabeli sumbangan pastinya, dan yang dipilih adalah yang mendorong
    # KEDUA patokan paling dekat ke n/3.
    seri_nol = (ov_benar == 0)
    layak = []
    if len(rendah) >= 2:
        # Kalau ov_benar = 0 kandidat rendah juga 0 -> seri tiga arah -> 1/3 ke keduanya.
        sumbang = (1.0 / 3, 1.0 / 3) if seri_nol else (1.0, 0.0)
        layak.append((sumbang, lambda: rnd.sample(rendah, 2)))
    if tinggi and rendah:
        sumbang = (1.0 / 2, 0.0) if seri_nol else (0.0, 0.0)
        layak.append((sumbang, lambda: [rnd.choice(tinggi), rnd.choice(rendah)]))
    if len(tinggi) >= 2:
        layak.append(((0.0, 1.0), lambda: rnd.sample(tinggi, 2)))
    if not layak:
        return None

    sasaran = (pakai[2] + 1) / 3.0           # pakai[2] = jumlah blok sejauh ini
    def jarak(opsi):
        (dt, dr), _ = opsi
        return (abs(pakai[0] + dt - sasaran) + abs(pakai[1] + dr - sasaran))
    rnd.shuffle(layak)                       # pemutus seri
    (dt, dr), ambil = min(layak, key=jarak)
    pakai[0] += dt
    pakai[1] += dr
    pakai[2] += 1
    return [kolam[i] for i in ambil()]


def olah(nama, pasangan, rnd, f):
    """Tulis blok untuk satu sumber; pengecoh HANYA dari kolam sumber itu."""
    kolam = [a for _, a in pasangan]
    tok, idf, inv = bangun_indeks(kolam)
    print("  %s: %d pasangan, kosakata indeks %d" % (nama, len(kolam), len(inv)))

    n = gagal = 0
    pakai = [0.0, 0.0, 0]     # [sumbangan TERTINGGI, sumbangan TERENDAH, jml blok]
    # DUA arah diukur, bukan satu.
    #
    # Mengukur hanya "pilih tumpang-tindih TERTINGGI" bisa menipu: angka rendah terlihat
    # seperti keberhasilan padahal artinya jalan pintasnya terbalik, dan aturan "pilih
    # yang TERENDAH" jadi menang. Sebuah tugas baru sah kalau KEDUA arah sama-sama tidak
    # informatif, yaitu keduanya di sekitar 33%.
    menang_benar = menang_rendah = 0
    for idx, (q, a) in enumerate(pasangan):
        q_set, a_set = set(kata(q)), set(kata(a))
        pengecoh = pengecoh_sulit(q_set, a_set, idx, kolam, tok, idf, inv, rnd, pakai)
        if pengecoh is None:
            gagal += 1
            continue
        kand = pengecoh + [a]
        rnd.shuffle(kand)
        label = kand.index(a)

        # Patokan tumpang-tindih: kandidat dengan kata-bersama terbanyak dengan kueri.
        # Kalau ia masih menunjuk jawaban benar, pengecohnya belum cukup sulit.
        nilai = [len(q_set & set(kata(k))) for k in kand]
        if nilai.index(max(nilai)) == label:
            menang_benar += 1
        if nilai.index(min(nilai)) == label:
            menang_rendah += 1

        f.write(">> " + q + "\n")
        for k in kand:
            f.write("- " + k + "\n")
        f.write("<< " + str(label + 1) + "\n\n")
        n += 1

    if n:
        print("    ditulis %d, gagal %d | patokan TERTINGGI %.1f%% | TERENDAH %.1f%%"
              % (n, gagal, 100.0 * menang_benar / n, 100.0 * menang_rendah / n))
        print("    sasaran penyeimbang: tertinggi %.0f, terendah %.0f (ideal %.0f masing2)"
              % (pakai[0], pakai[1], pakai[2] / 3.0))
    return n


def main():
    rnd = random.Random(2026)

    xp = muat_xpersona(SUMBER_XP)
    gen = muat_teks(GENERASI)
    uji = muat_xpersona(UJI_XP)
    dev = muat_xpersona(DEV_XP)
    print("dibaca : XPersona %d, generasi %d" % (len(xp), len(gen)))

    # KEBOCORAN -- disaring terhadap UJI **dan** DEV. Pipeline lama hanya menyaring uji;
    # sekarang dev dipakai memilih epoch, jadi kebocoran ke dev akan merusak pemilihan itu
    # sama merusaknya dengan kebocoran ke ujian merusak pelaporan.
    buang_q = set(q for q, _ in uji) | set(q for q, _ in dev)
    buang_a = set(a for _, a in uji) | set(a for _, a in dev)
    for nama, lst in (("XPersona", xp), ("generasi", gen)):
        n0 = len(lst)
        lst[:] = [(q, a) for q, a in lst if q not in buang_q and a not in buang_a]
        print("kebocoran %-9s: %d dibuang (%.2f%%) -> %d"
              % (nama, n0 - len(lst), 100.0 * (n0 - len(lst)) / n0, len(lst)))

    print("")
    with io.open(KELUAR, "w", encoding="utf-8") as f:
        n1 = olah("XPersona", xp, rnd, f)
        n2 = olah("generasi", gen, rnd, f)

    print("")
    print("ditulis: %s (%d blok)" % (KELUAR, n1 + n2))

    isi = io.open(KELUAR, encoding="utf-8").read().split("\n\n")
    lab = [b.strip().split("\n")[-1] for b in isi if b.strip()]
    h = collections.Counter(lab)
    print("  sebaran label: %s" % dict(sorted(h.items())))
    print("")
    print("KEDUA patokan di atas harus dekat 33% (acak).")
    print("  ~46% TERTINGGI  -> pengecoh masih terlalu mudah")
    print("  jauh DI BAWAH 33% TERTINGGI -> jalan pintas TERBALIK; 'pilih terendah' menang,")
    print("  dan model akan belajar aturan yang tidak berlaku di ujian.")


if __name__ == "__main__":
    main()
