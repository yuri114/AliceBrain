"""Data latih PENGECOH KEMBARAN: kata nyaris sama, makna BEDA. Berkas ujian TIDAK disentuh.

KENAPA ADA
----------
25 Sep: attention pooling gugur (dev 60,9 lawan 62,0; uji struktur 8,3 lawan 6,9; |w| ~0,2 --
atensi nyaris rata). Model diberi KEBEBASAN menonjolkan kata penentu makna dan tidak
memakainya. Tafsir: data latih tidak pernah MENUNTUTNYA. Pengecoh acak (dan pengecoh sulit
23 Sep) selalu berbeda di banyak kata, jadi kata-bersama/topik sudah cukup untuk menang.

KENAPA TUGAS TERPISAH, BUKAN PENGECOH DI TUGAS TANYA->BALAS
---------------------------------------------------------
Di dialog, balasan yang dinegasikan sering JUGA balasan sah: "punya hewan?" -> "aku punya
kucing" dan "aku tidak punya kucing" dua-duanya nyambung. Melabelinya salah = mengajari model
bahwa jawaban sah itu salah (masalah false-negative, sama dengan AMBANG_PARAFRASA di
gabung_korpus_sulit.py). Jadi dipakai tugas yang labelnya PASTI benar oleh konstruksi:

    >> S                      (kalimat asli dari kolam balasan latih)
    - S' suntingan PENJAGA    (makna SAMA:  tidak->nggak, saya->aku, senang->gembira, ...)
    - S* suntingan PEMBALIK   (makna BEDA:  sisip/buang negasi, sudah<->belum, antonim)
    - R  kalimat acak         (jangkar mudah, menjaga tugas tetap berbentuk "cocokkan makna")
    << posisi S'

Format sama persis dengan blok tanya->balas, jadi trainer tidak diubah.

JALAN PINTAS YANG HARUS MATI (pelajaran pengecoh sulit v1: jalan pintas bisa TERBALIK)
------------------------------------------------------------------------------------
S' dan S* sama-sama berbeda ~1 kata dari S. Yang diukur antara S' dan S* (acak = 50%):
    jaccard   : pilih yang kata-bersamanya dengan S paling banyak
    panjang   : pilih yang jumlah katanya paling dekat dengan S
    gaul      : pilih yang MEMASUKKAN kata gaul baru (nggak/udah/aja/aku...) -- penjaga banyak
                berupa formal->gaul, jadi ini risiko nyata; dilawan dengan arah dua-duanya
                (gaul->formal juga) dan negasi sisipan berbentuk gaul juga
Semua dilaporkan DUA ARAH (aturan & kebalikannya). Yang TIDAK dianggap jalan pintas: "jumlah
negasi berubah" -- itu memang makna yang mau diajarkan.

PENGGARIS (ditetapkan SEBELUM melatih)
-------------------------------------
Uji struktur (72 butir) kategori NEGASI dibangun dengan prosedur yang MIRIP (sisip "tidak") ->
dilaporkan terpisah sebagai DALAM-SEBARAN, bukan bukti paham. Bukti TRANSFER = 60 butir sisanya
(peran, banding, waktu, kuantor, relasi), yang tidak dibangkitkan di sini. Catatan: kategori
banding memakai ANTONIM di PARAFRASE-nya ("lebih tinggi" = dibalik "lebih pendek"), jadi model
yang belajar "antonim = beda makna" secara kaku justru bisa TURUN di banding -- itu uji
komposisi yang sah, dicatat sebelumnya supaya tidak ditafsir belakangan.
Tugas utama (dev XPersona) tidak boleh turun berarti; garis finis tetap UJI BICARA.
Tambahan: kembar_dev dibangun dari balasan DEV (bukan latih) -- mengukur apakah tugas ini
dipelajari sama sekali, bukan makna umum.

Pakai: python data_prep/buat_kembar.py
"""
import collections
import io
import os
import random
import re

import gabung_korpus_sulit as gks

DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
KELUAR_LATIH = os.path.join(DATA, "train_kembar.txt")
KELUAR_DEV = os.path.join(DATA, "kembar_dev.txt")
GABUNG_ASAL = os.path.join(DATA, "train_gabungan.txt")
GABUNG_KELUAR = os.path.join(DATA, "train_gabungan_kembar.txt")
STRUKTUR = os.path.join(DATA, "struktur_kembar.tsv")

N_LATIH = 40000           # ~20% dari 165.090 blok tanya->balas
N_DEV = 1500
MIN_KATA, MAKS_KATA = 4, 20

PRONOMINA = {"aku", "saya", "kamu", "anda", "dia", "kami", "kita", "mereka", "ia"}
NEGASI = {"tidak", "nggak", "gak", "enggak", "ga", "bukan", "tak"}
# kata yang tidak boleh langsung didahului negasi sisipan (hasilnya bukan kalimat)
JANGAN_SESUDAH_PRONOMINA = NEGASI | PRONOMINA | {
    "sudah", "udah", "belum", "akan", "juga", "yang", "dan", "atau", "adalah", "ini", "itu",
    "di", "ke", "dari", "untuk", "dengan", "pada", "bahwa", "jadi", "tapi", "tetapi", "karena",
    "sih", "ya", "kok", "pun", "lah", "kan", "telah", "pernah", "masih", "sedang", "lagi",
    "baru", "hanya", "cuma", "sangat", "benar", "memang", "punya"}  # "punya": sering nomina
                                                                    # ("saya punya" boleh, tapi
                                                                    # "dia punya" = milik dia)
ANTONIM = [
    ("suka", "benci"), ("senang", "sedih"), ("besar", "kecil"), ("panas", "dingin"),
    ("mudah", "sulit"), ("murah", "mahal"), ("cepat", "lambat"), ("tinggi", "pendek"),
    ("banyak", "sedikit"), ("selalu", "jarang"), ("baik", "buruk"), ("kaya", "miskin"),
    ("tua", "muda"), ("baru", "lama"), ("pagi", "malam"), ("siang", "malam"),
    ("masuk", "keluar"), ("naik", "turun"), ("buka", "tutup"), ("menang", "kalah"),
    ("awal", "akhir"), ("dekat", "jauh"), ("ramai", "sepi"), ("berat", "ringan"),
    ("kuat", "lemah"), ("benar", "salah"), ("ingat", "lupa"), ("datang", "pergi"),
    ("lapar", "kenyang"), ("gemuk", "kurus"), ("tertarik", "bosan"), ("rajin", "malas"),
    ("sehat", "sakit"), ("terang", "gelap"), ("bersih", "kotor"), ("lebih", "kurang"),
    ("sering", "jarang"), ("pintar", "bodoh"), ("aman", "bahaya"), ("mulai", "berhenti"),
]
SINONIM = [
    ("senang", "gembira"), ("pintar", "pandai"), ("besar", "gede"), ("cantik", "indah"),
    ("bicara", "ngobrol"), ("mungkin", "barangkali"), ("sangat", "amat"), ("betul", "benar"),
    ("hanya", "cuma"), ("sekarang", "kini"), ("tetapi", "tapi"), ("karena", "sebab"),
    ("bagus", "keren"), ("ingin", "mau"), ("melihat", "menonton"),
    ("pekerjaan", "kerjaan"), ("teman", "kawan"), ("bisa", "dapat"), ("mengerti", "paham"),
    ("sering", "kerap"), ("mobil", "kendaraan"), ("uang", "duit"), ("capek", "lelah"),
    ("takut", "ngeri"), ("cepat", "segera"), ("banyak", "berlimpah"), ("sebentar", "sejenak"),
]
# penjaga GAUL<->FORMAL dua arah (arah dipilih acak supaya "memasukkan kata gaul" tak informatif)
GAUL = [("tidak", "nggak"), ("tidak", "gak"), ("sudah", "udah"), ("saja", "aja"),
        ("kalau", "kalo"), ("saya", "aku"), ("anda", "kamu"), ("begitu", "gitu"),
        ("sedang", "lagi"), ("bagaimana", "gimana"), ("mengapa", "kenapa")]
KATA_GAUL = {g for _, g in GAUL} | {"enggak", "ga", "banget", "ngobrol", "gede", "duit", "kerjaan",
                                    "sih", "deh", "dong", "nih", "kok", "loh", "lho"}

TOKEN = re.compile(r"\w+|[^\w\s]+|\s+", re.UNICODE)


def pecah(s):
    return TOKEN.findall(s)


def kata_idx(tok):
    return [i for i, t in enumerate(tok) if re.match(r"\w", t)]


def tiru_huruf(asal, baru):
    return baru.capitalize() if asal[:1].isupper() else baru


def ganti_satu(tok, pasangan, rnd):
    """Ganti SATU kemunculan kata dari daftar pasangan (dua arah). Kembalikan (tok_baru, jenis) / None."""
    peta = collections.defaultdict(list)
    for a, b in pasangan:
        peta[a].append(b)
        peta[b].append(a)
    calon = [i for i in kata_idx(tok) if tok[i].lower() in peta]
    if not calon:
        return None
    i = rnd.choice(calon)
    baru = list(tok)
    baru[i] = tiru_huruf(tok[i], rnd.choice(peta[tok[i].lower()]))
    return baru


# ---------------------------------------------------------------- PEMBALIK (makna beda)
def balik_buang_negasi(tok, rnd):
    ki = kata_idx(tok)
    calon = [j for j in range(len(ki) - 1) if tok[ki[j]].lower() in NEGASI - {"bukan"}]
    if not calon:
        return None
    j = rnd.choice(calon)
    i = ki[j]
    baru = list(tok)
    del baru[i:ki[j + 1]]                       # buang kata negasi + spasi sesudahnya
    if tok[i][:1].isupper():
        k = kata_idx(baru)
        baru[k[0]] = baru[k[0]].capitalize() if k else baru[0]
    return baru


def balik_sisip_negasi(tok, rnd):
    ki = kata_idx(tok)
    calon = [j for j in range(len(ki) - 1)
             if tok[ki[j]].lower() in PRONOMINA
             and tok[ki[j + 1]].lower() not in JANGAN_SESUDAH_PRONOMINA
             and ki[j + 1] == ki[j] + 2 and tok[ki[j] + 1] == " "]
    if not calon:
        return None
    j = rnd.choice(calon)
    neg = rnd.choice(["tidak", "tidak", "nggak", "gak"])   # 50% gaul, sama dgn PARTIKEL_SISIP
    baru = list(tok)
    baru[ki[j + 1]:ki[j + 1]] = [neg, " "]
    return baru


def balik_sudah_belum(tok, rnd):
    return ganti_satu(tok, [("sudah", "belum"), ("udah", "belum")], rnd)


def balik_antonim(tok, rnd):
    return ganti_satu(tok, ANTONIM, rnd)


# PEMBALIK dikelompokkan per JENIS SUNTINGAN. Versi pertama berkas ini mencampur jenis dan
# hasilnya "pilih yang panjangnya sama dengan S" menang 80%: pembalik kebanyakan MENYISIP
# ("tidak", +1 kata), penjaga kebanyakan MENGGANTI (0 kata). Model bisa menang tanpa makna.
# Sekarang tiap blok memakai jenis yang SAMA untuk penjaga & pembalik: sisip-lawan-sisip
# (di posisi yang sama: "saya tidak suka" lawan "saya sih suka"), buang-lawan-buang,
# ganti-lawan-ganti. Satu-satunya beda yang tersisa adalah IDENTITAS katanya.
PEMBALIK = {"sisip": [("sisip_negasi", balik_sisip_negasi)],
            "buang": [("buang_negasi", balik_buang_negasi)],
            "ganti": [("sudah_belum", balik_sudah_belum), ("antonim", balik_antonim)]}


# ---------------------------------------------------------------- PENJAGA (makna sama)
# partikel netral: sisipnya di slot yang SAMA dengan sisip_negasi (sesudah pronomina)
# 50% gaul ("sih") persis seperti negasi sisipan (tidak / nggak,gak) -- lihat jalan pintas "gaul"
PARTIKEL_SISIP = ["sih", "memang"]
# kata yang dibuang tanpa membalik kebenaran kalimat (penguat & partikel)
BISA_DIBUANG = {"sih", "deh", "dong", "nih", "kok", "loh", "lho", "memang", "sekali", "sangat",
                "banget", "juga", "benar-benar", "cukup", "agak", "kan"}


def jaga_gaul(tok, rnd):
    return ganti_satu(tok, GAUL, rnd)


def jaga_sinonim(tok, rnd):
    return ganti_satu(tok, SINONIM, rnd)


def jaga_sisip_partikel(tok, rnd):
    """Cermin balik_sisip_negasi: slot & syarat sama persis, hanya katanya netral."""
    ki = kata_idx(tok)
    calon = [j for j in range(len(ki) - 1)
             if tok[ki[j]].lower() in PRONOMINA
             and tok[ki[j + 1]].lower() not in JANGAN_SESUDAH_PRONOMINA
             and ki[j + 1] == ki[j] + 2 and tok[ki[j] + 1] == " "]
    if not calon:
        return None
    j = rnd.choice(calon)
    baru = list(tok)
    baru[ki[j + 1]:ki[j + 1]] = [rnd.choice(PARTIKEL_SISIP), " "]
    return baru


def jaga_buang_partikel(tok, rnd):
    ki = kata_idx(tok)
    calon = [j for j in range(len(ki) - 1) if tok[ki[j]].lower() in BISA_DIBUANG]
    if not calon:
        return None
    j = rnd.choice(calon)
    i = ki[j]
    baru = list(tok)
    del baru[i:ki[j + 1]]
    if tok[i][:1].isupper():
        k = kata_idx(baru)
        if k:
            baru[k[0]] = baru[k[0]].capitalize()
    return baru


PENJAGA = {"sisip": [("sisip_partikel", jaga_sisip_partikel)],
           "buang": [("buang_partikel", jaga_buang_partikel)],
           # "gaul" (tidak->nggak, saya->aku ...) DIKELUARKAN: korpus mayoritas formal, jadi
           # suntingan ini hampir selalu formal->gaul, sementara antonim tak pernah memasukkan
           # kata gaul -> "pilih yang ada kata gaul baru" menang 56-60% (run kedua berkas ini).
           "ganti": [("sinonim", jaga_sinonim)]}


def coba(ops, tok, rnd):
    urut = list(ops)
    rnd.shuffle(urut)
    for nama, f in urut:
        h = f(tok, rnd)
        if h is not None and "".join(h) != "".join(tok):
            return nama, "".join(h)
    return None


# ---------------------------------------------------------------- jalan pintas
def kset(s):
    return set(gks.kata(s))


def ukur_jalan_pintas(blok):
    """Aturan dibandingkan antara penjaga & pembalik saja (acak = 50%)."""
    hasil = collections.Counter()
    for s, jaga, balik, _ in blok:
        a = kset(s)
        for nama, f in (("jaccard", lambda x: gks.jaccard(kset(x), a)),
                        ("panjang", lambda x: -abs(len(gks.kata(x)) - len(gks.kata(s)))),
                        ("gaul", lambda x: len((kset(x) - a) & KATA_GAUL))):
            fj, fb = f(jaga), f(balik)
            if fj > fb:
                hasil[nama + "_tinggi"] += 1
            elif fj < fb:
                hasil[nama + "_rendah"] += 1
            else:
                hasil[nama + "_tinggi"] += 0.5     # seri = setengah ke tiap arah
                hasil[nama + "_rendah"] += 0.5
    n = float(len(blok))
    return {k: 100.0 * v / n for k, v in hasil.items()}


def bangun(kalimat, n, rnd, kolam_acak):
    blok, jenis = [], collections.Counter()
    urut = list(range(len(kalimat)))
    rnd.shuffle(urut)
    for i in urut:
        if len(blok) >= n:
            break
        s = kalimat[i]
        tok = pecah(s)
        jenis_ok = list(PEMBALIK)
        rnd.shuffle(jenis_ok)
        for jn in jenis_ok:
            b = coba(PEMBALIK[jn], tok, rnd)
            j = coba(PENJAGA[jn], tok, rnd)
            if b is not None and j is not None:
                break
        else:
            continue
        jenis[("jenis", jn)] += 1
        blok.append((s, j[1], b[1], jn))
        jenis[("balik", b[0])] += 1
        jenis[("jaga", j[0])] += 1
    return blok, jenis


def tulis(path, blok, kolam_acak, rnd):
    lab = collections.Counter()
    with io.open(path, "w", encoding="utf-8") as f:
        for s, jaga, balik, _ in blok:
            r = rnd.choice(kolam_acak)
            while r == s:
                r = rnd.choice(kolam_acak)
            kand = [jaga, balik, r]
            rnd.shuffle(kand)
            label = kand.index(jaga)
            lab[label + 1] += 1
            f.write(">> " + s + "\n")
            for k in kand:
                f.write("- " + k + "\n")
            f.write("<< " + str(label + 1) + "\n\n")
    return lab


def saring(pasangan, larang):
    out = []
    for _, a in pasangan:
        a = " ".join(a.split())
        nk = len(gks.kata(a))
        if MIN_KATA <= nk <= MAKS_KATA and a.lower() not in larang:
            out.append(a)
    return sorted(set(out))


def lapor(nama, blok, jenis, lab):
    print("%s: %d blok | sebaran label %s" % (nama, len(blok), dict(sorted(lab.items()))))
    tot = collections.Counter()
    for (peran, j), c in jenis.items():
        tot[peran] += c
    for (peran, j), c in sorted(jenis.items()):
        print("    %-6s %-13s %6d (%.1f%%)" % (peran, j, c, 100.0 * c / tot[peran]))
    print("  jalan pintas penjaga-lawan-pembalik (acak 50%; KEDUA arah harus dekat 50),")
    print("  juga PER JENIS -- jalan pintas di dalam satu jenis tetap bisa dieksploitasi:")
    for jn in ["SEMUA"] + sorted(set(b[3] for b in blok)):
        sub = blok if jn == "SEMUA" else [b for b in blok if b[3] == jn]
        jp = ukur_jalan_pintas(sub)
        print("    %-6s n=%-6d " % (jn, len(sub)) + " | ".join(
            "%s %.1f" % (k, jp[k + "_tinggi"]) for k in ("jaccard", "panjang", "gaul")))


def main():
    rnd = random.Random(2509)
    xp = gks.muat_xpersona(gks.SUMBER_XP)
    gen = gks.muat_teks(gks.GENERASI)
    uji = gks.muat_xpersona(gks.UJI_XP)
    dev = gks.muat_xpersona(gks.DEV_XP)

    # Kebocoran: kalimat uji/dev XPersona DAN seluruh kalimat uji struktur dilarang jadi jangkar.
    larang = set(" ".join(t.split()).lower() for q, a in uji + dev for t in (q, a))
    for baris in io.open(STRUKTUR, encoding="utf-8").read().splitlines()[1:]:
        for t in baris.split("\t")[1:]:
            larang.add(" ".join(t.split()).lower())

    latih = saring(xp + gen, larang)
    kalimat_dev = saring(dev, set())          # dev: HANYA untuk kembar_dev, tak pernah dilatih
    kalimat_dev = [s for s in kalimat_dev if s not in set(latih)]
    print("kalimat jangkar: latih %d | dev %d" % (len(latih), len(kalimat_dev)))

    blok_l, jenis_l = bangun(latih, N_LATIH, rnd, latih)
    lab_l = tulis(KELUAR_LATIH, blok_l, latih, rnd)
    lapor("LATIH " + KELUAR_LATIH, blok_l, jenis_l, lab_l)

    blok_d, jenis_d = bangun(kalimat_dev, N_DEV, rnd, kalimat_dev)
    lab_d = tulis(KELUAR_DEV, blok_d, kalimat_dev, rnd)
    lapor("DEV   " + KELUAR_DEV, blok_d, jenis_d, lab_d)

    # Gabungan: tanya->balas lama + kembaran. Trainer mengacak urutan blok tiap epoch.
    asal = io.open(GABUNG_ASAL, encoding="utf-8").read().rstrip("\n") + "\n\n"
    tambah = io.open(KELUAR_LATIH, encoding="utf-8").read()
    with io.open(GABUNG_KELUAR, "w", encoding="utf-8") as f:
        f.write(asal + tambah)
    n_asal = sum(1 for b in asal.split("\n\n") if b.strip())
    print("")
    print("gabungan: %s = %d lama + %d kembaran = %d blok"
          % (GABUNG_KELUAR, n_asal, len(blok_l), n_asal + len(blok_l)))
    print("")
    print("CONTOH (5 acak):")
    for s, j, b, _ in rnd.sample(blok_l, 5):
        print("  S : " + s)
        print("  S': " + j)
        print("  S*: " + b)
        print("")


if __name__ == "__main__":
    main()
