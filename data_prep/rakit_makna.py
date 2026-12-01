"""Rakit butir JALUR MAKNA (S, P, K, K2) jadi blok latih 3-kandidat -- desain 2x2 berimbang.

KENAPA ADA
----------
Butir makna datang dari dua sumber (templat & tulisan Claude per batch). Blok latih berbentuk
sama dengan blok tanya->balas (">> kueri / - kandidat x3 / << label"), jadi trainer tak diubah.

MASALAHNYA: TIGA jalan pintas, bukan satu
-----------------------------------------
Kata-bersama dengan kueri bisa menunjuk jawaban lewat PERINGKAT:
    tertinggi  -- kalau jawaban benar selalu paling mirip (mis. hanya suntingan kecil)
    terendah   -- kalau jawaban benar selalu paling beda (mis. hanya {P, K, K2}: K selalu
                  tertinggi, dan P/K2 sama rendah -> "tolak yang paling mirip" menang)
    TENGAH     -- jalan pintas yang tak terlihat kalau hanya dua arah yang diukur: campuran
                  {P,K,K2} dan {S',K,K2} menaruh jawaban benar di peringkat 2 separuh waktu
Satu-satunya keadaan aman: peringkat jawaban benar TERSEBAR RATA di 1/2/3. Maka tiap butir
punya beberapa RAGAM blok, dan penyeimbang (sama dengan gabung_korpus_sulit.py) memilih
ragam yang mendorong sebaran peringkat paling dekat ke 1/3 masing-masing:

    ragam        kandidat                 jawaban   peringkat khas
    A  parafrase {P,  K,  K2}             P         2-3
    A2 +suntingan{P,  K,  Kauto}          P         3      (Kauto = pembalik otomatis dari S)
    B  suntingan {S', K,  K2}             S'        1-2    (S'   = penjaga otomatis dari S)
    B2           {S', K2, Kauto}          S'        1-2

Kueri juga dipakai dari DUA sisi: S (jawaban P/S') dan K (jawaban K2/K'), supaya "makna S"
dan "makna K" sama-sama pernah jadi yang benar -- K bukan "kalimat yang selalu salah".

Penyunting otomatis (S', K', Kauto) dipinjam dari buat_kembar.py v3 (jalan pintas panjang/
jaccard/gaul sudah diseimbangkan di sana).

PORSI SUMBER: tulisan Claude jauh lebih sedikit (~1 rb lawan 14 rb templat) tapi satu-satunya
sumber keragaman alami. Butir Claude dipakai di KEDUA sisi kueri x dua ragam; templat satu blok
per butir. 10% butir Claude DISISIHKAN jadi makna_dev (tak pernah dilatih).

Pakai: python data_prep/rakit_makna.py
Lalu : ./dump_cocok.exe data/train_gabungan_makna.txt data/vocab_cerita.bpe data/gabungan_makna_train.bin
       ./dump_cocok.exe data/makna_dev.txt data/vocab_cerita.bpe data/makna_dev.bin
"""
import collections
import glob
import io
import os
import random
import sys

import buat_kembar as bk

DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
sys.path.insert(0, os.path.abspath(os.path.join(DIR, "..")))
from hasilkan_makna import POLA_TAHAN, jac  # noqa: E402

TEMPLAT = os.path.join(DATA, "makna_templat.tsv")
CLAUDE = sorted(glob.glob(os.path.join(DATA, "makna_claude", "batch_*_lolos.tsv")))
DASAR = os.path.join(DATA, "train_gabungan_kembar.txt")      # tanya->balas + kembaran lama
KELUAR_LATIH = os.path.join(DATA, "train_makna.txt")
KELUAR_DEV = os.path.join(DATA, "makna_dev.txt")
KELUAR_GABUNG = os.path.join(DATA, "train_gabungan_makna.txt")
STRUKTUR = os.path.join(DATA, "struktur_kembar.tsv")
PORSI_DEV = 0.10


def baca(path):
    return [tuple(b.split("\t")) for b in io.open(path, encoding="utf-8").read().splitlines()[1:]
            if b.count("\t") == 4]


# Partikel penutup NETRAL (tak mengubah kebenaran kalimat). Dipakai dua kali:
#  1. cadangan penjaga S' bila penyunting buat_kembar tak berlaku -- run pertama berkas ini
#     tanpa cadangan: S' langka di kalimat templat -> jawaban benar hampir selalu paling BEDA
#     katanya -> "pilih terendah" menang 63,1% (negasi 93,1%).
#  2. DERAU: tiap kandidat (benar maupun salah) diberi partikel acak dengan peluang sama,
#     supaya "kandidat berpartikel = benar" tidak jadi jalan pintas baru.
PARTIKEL = [", kok", ", lho", ", sih"]
P_DERAU = 0.2


def beri_partikel(kalimat, rnd):
    k = kalimat.rstrip()
    akhir = k[-1] if k and k[-1] in ".!?" else ""
    inti = k[:-1] if akhir else k
    if any(inti.endswith(p) for p in PARTIKEL):
        return kalimat
    return inti + rnd.choice(PARTIKEL) + (akhir or ".")


def sunting(kalimat, ops, rnd, cadangan=False):
    """Satu suntingan otomatis (penjaga = makna sama, pembalik = makna beda), atau None."""
    tok = bk.pecah(kalimat)
    semua = [op for jenis in ops.values() for op in jenis]
    h = bk.coba(semua, tok, rnd)
    if h is None or POLA_TAHAN.search(h[1].lower()):
        return beri_partikel(kalimat, rnd) if cadangan else None
    return h[1]


def derau(kalimat, rnd):
    return beri_partikel(kalimat, rnd) if rnd.random() < P_DERAU else kalimat


def peringkat(kueri, kand, label):
    """Peringkat jawaban benar menurut kata-bersama (0 = tertinggi). Seri dibagi rata."""
    skor = [jac(kueri, k) for k in kand]
    lebih = sum(1 for i, s in enumerate(skor) if i != label and s > skor[label])
    seri = sum(1 for i, s in enumerate(skor) if i != label and s == skor[label])
    return [(lebih + j, 1.0 / (seri + 1)) for j in range(seri + 1)]


def ragam(q, benar, salah_kembar, salah_parafrase, suntingan_benar, suntingan_salah, lain=None):
    out = [("A", q, [benar, salah_kembar, salah_parafrase], 0)]
    # C: {S', K2, kalimat butir LAIN sekategori}. Blok ini mudah dan hampir tak mengajar apa pun;
    # ia ada HANYA supaya penyeimbang bisa menaruh jawaban benar di peringkat 1 pada kategori
    # PERAN: di sana K memakai kata yang PERSIS sama dengan S (hanya peran ditukar), jadi selama
    # K ada di blok, jawaban benar mustahil jadi yang paling mirip (run 2: peran tertinggi 19,8%).
    if suntingan_benar and lain:
        out.append(("C", q, [suntingan_benar, salah_parafrase, lain], 0))
    # D: {P, K, kalimat lain} -> jawaban benar di TENGAH. Di templat NEGASI, peringkat 2 hampir
    # mustahil tanpa ini (P selalu paling beda, S' selalu paling mirip): run 3 negasi tengah 23,3%.
    if lain:
        out.append(("D", q, [benar, salah_kembar, lain], 0))
    if suntingan_salah:
        out.append(("A2", q, [benar, salah_kembar, suntingan_salah], 0))
    if suntingan_benar:
        out.append(("B", q, [suntingan_benar, salah_kembar, salah_parafrase], 0))
        if suntingan_salah:
            out.append(("B2", q, [suntingan_benar, salah_parafrase, suntingan_salah], 0))
    return [o for o in out if len(set(o[2])) == 3 and q not in o[2]]


def main():
    rnd = random.Random(2610)
    struktur = []
    for baris in io.open(STRUKTUR, encoding="utf-8").read().splitlines()[1:]:
        struktur += baris.split("\t")[1:]

    claude = [b for f in CLAUDE for b in baca(f)]
    rnd.shuffle(claude)
    n_dev = int(len(claude) * PORSI_DEV)
    dev, claude_latih = claude[:n_dev], claude[n_dev:]
    templat = baca(TEMPLAT)
    print("butir: Claude %d (latih %d, dev %d) | templat %d"
          % (len(claude), len(claude_latih), len(dev), len(templat)))

    # templat: pembuangan yang terlalu mirip uji struktur (batch Claude sudah lewat `periksa`)
    n0 = len(templat)
    templat = [b for b in templat if max(jac(x, u) for x in b[1:] for u in struktur) < 0.7]
    print("templat mirip uji struktur dibuang: %d" % (n0 - len(templat)))

    kolam_kat = collections.defaultdict(list)
    for b in claude_latih + templat:
        kolam_kat[b[0]].append(b[1])

    def calon(butir, sisi_ganda):
        kat, s, p, k, k2 = butir
        sisi = [(s, p, k, k2), (k, k2, s, p)]
        if not sisi_ganda:
            sisi = [rnd.choice(sisi)]
        out = []
        for q, benar, kembar, para in sisi:
            lain = rnd.choice(kolam_kat[kat])
            opsi = ragam(q, benar, kembar, para, sunting(q, bk.PENJAGA, rnd, cadangan=True),
                         sunting(q, bk.PEMBALIK, rnd), lain if lain not in (s, k) else None)
            # derau partikel pada SEMUA kandidat, sebelum peringkat dihitung
            opsi = [(r, qq, [derau(k, rnd) for k in kand], lab) for r, qq, kand, lab in opsi]
            out.append([o for o in opsi if len(set(o[2])) == 3 and o[1] not in o[2]])
        return out

    # Sebaran peringkat jawaban benar, PER KATEGORI. Penyeimbang global saja memberi 34/32/33
    # secara total tapi peran "tengah" 47,5% dan negasi "tertinggi" 45,1% -- kategori mudah
    # dikenali dari permukaan kalimat, jadi jalan pintas per kategori tetap bisa dipakai.
    hitung_kat = collections.defaultdict(lambda: [0.0, 0.0, 0.0])

    def pilih(opsi_list, n_ambil, hitung):
        """Dari ragam yang layak, ambil n yang mendorong sebaran peringkat paling rata."""
        dipilih = []
        opsi_list = [seimbangkan_partikel(o, catat=False) for o in opsi_list]
        for _ in range(min(n_ambil, len(opsi_list))):
            def jarak(o):
                h = list(hitung)
                for r, w in peringkat(o[1], o[2], o[3]):
                    h[r] += w
                rata = sum(h) / 3.0
                return sum(abs(x - rata) for x in h)
            rnd.shuffle(opsi_list)
            o = min(opsi_list, key=jarak)
            opsi_list.remove(o)
            for r, w in peringkat(o[1], o[2], o[3]):
                hitung[r] += w
            dipilih.append(o)
        return dipilih

    # PENYEIMBANG PARTIKEL. Derau acak saja tidak cukup: S' cadangan SELALU berpartikel, jadi
    # run 4 memberi partikel di 49,4% jawaban benar lawan 19,8% jawaban salah, dan aturan
    # "pilih yang berpartikel" menang 50,9% (acak 33,3). Di sini kandidat SALAH diberi partikel
    # setiap kali lajunya tertinggal dari laju jawaban benar.
    laju = {"benar": [0, 0], "salah": [0, 0]}      # [berpartikel, total]

    def punya_partikel(x):
        return any(p in x for p in PARTIKEL)

    def seimbangkan_partikel(o, catat=True):
        """catat=False: pratinjau (penyeimbang peringkat menilai kandidat FINAL), tanpa
        mengubah laju. Run 5 memasang partikel SESUDAH memilih -> peringkat bergeser, tertinggi
        naik ke 37,4%."""
        r, q, kand, lab = o
        kand = list(kand)
        b0, b1 = laju["benar"][0] + punya_partikel(kand[lab]), laju["benar"][1] + 1
        s0, s1 = laju["salah"]
        for i in range(3):
            if i == lab:
                continue
            target = b0 / float(b1)
            if not punya_partikel(kand[i]) and s0 < target * (s1 + 1):
                x = beri_partikel(kand[i], rnd)
                if x not in kand and x != q:
                    kand[i] = x
            s0 += punya_partikel(kand[i])
            s1 += 1
        if catat:
            laju["benar"][:] = [b0, b1]
            laju["salah"][:] = [s0, s1]
        return (r, q, kand, lab)

    def blok_dari(butir_list, sisi_ganda, n_per_sisi, jenis):
        blok = []
        for b in butir_list:
            for opsi in calon(b, sisi_ganda):
                for o in pilih(opsi, n_per_sisi, hitung_kat[b[0]]):
                    blok.append((jenis, b[0]) + o)
                    r, q, kand, lab = o          # catat laju partikel untuk blok yang DIPILIH
                    laju["benar"][0] += punya_partikel(kand[lab])
                    laju["benar"][1] += 1
                    for i in range(3):
                        if i != lab:
                            laju["salah"][0] += punya_partikel(kand[i])
                            laju["salah"][1] += 1
        return blok

    blok_latih = blok_dari(claude_latih, True, 2, "claude") + blok_dari(templat, False, 1, "templat")
    hitung_kat.clear()
    blok_dev = blok_dari(dev, True, 1, "claude")

    def tulis(path, blok):
        lab = collections.Counter()
        with io.open(path, "w", encoding="utf-8") as f:
            for _, _, _, q, kand, label in blok:
                urut = list(range(3))
                rnd.shuffle(urut)
                kk = [kand[i] for i in urut]
                lab[urut.index(label) + 1] += 1
                f.write(">> " + q + "\n")
                for k in kk:
                    f.write("- " + k + "\n")
                f.write("<< " + str(urut.index(label) + 1) + "\n\n")
        return lab

    rnd.shuffle(blok_latih)
    for nama, path, blok in (("LATIH", KELUAR_LATIH, blok_latih), ("DEV", KELUAR_DEV, blok_dev)):
        lab = tulis(path, blok)
        n = float(len(blok))
        pr = [0.0, 0.0, 0.0]
        for _, _, _, q, kand, label in blok:
            for r, w in peringkat(q, kand, label):
                pr[r] += w
        per_jenis = collections.Counter((b[0], b[2]) for b in blok)
        print("")
        print("%s: %s -> %d blok | label %s" % (nama, path, len(blok), dict(sorted(lab.items()))))
        print("  ragam: %s" % dict(sorted(per_jenis.items())))
        print("  JALAN PINTAS kata-bersama (acak 33,3%%; KETIGANYA harus dekat 33):")
        print("    pilih TERTINGGI %.1f%% | pilih TENGAH %.1f%% | pilih TERENDAH %.1f%%"
              % (100 * pr[0] / n, 100 * pr[1] / n, 100 * pr[2] / n))
        per_kat = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
        for b in blok:
            for r, w in peringkat(b[3], b[4], b[5]):
                per_kat[b[1]][r] += w
        for kat, v in sorted(per_kat.items()):
            t = sum(v)
            print("    %-8s tertinggi %.1f | tengah %.1f | terendah %.1f"
                  % (kat, 100 * v[0] / t, 100 * v[1] / t, 100 * v[2] / t))
        # jalan pintas PARTIKEL (dua arah: pilih yang berpartikel / yang tanpa partikel)
        ya = tidak = 0.0
        for b in blok:
            f = [punya_partikel(x) for x in b[4]]
            s = sum(f)
            ya += (f[b[5]] / float(s)) if s else 1 / 3.0
            ya_not = [not x for x in f]
            s2 = sum(ya_not)
            tidak += (ya_not[b[5]] / float(s2)) if s2 else 1 / 3.0
        print("    partikel: pilih BERPARTIKEL %.1f%% | pilih TANPA partikel %.1f%%"
              % (100 * ya / n, 100 * tidak / n))

    dasar = io.open(DASAR, encoding="utf-8").read().rstrip("\n") + "\n\n"
    tambah = io.open(KELUAR_LATIH, encoding="utf-8").read()
    with io.open(KELUAR_GABUNG, "w", encoding="utf-8") as f:
        f.write(dasar + tambah)
    n_dasar = sum(1 for b in dasar.split("\n\n") if b.strip())
    print("")
    print("gabungan: %s = %d lama (tanya->balas + kembaran) + %d makna = %d blok"
          % (KELUAR_GABUNG, n_dasar, len(blok_latih), n_dasar + len(blok_latih)))


if __name__ == "__main__":
    main()
