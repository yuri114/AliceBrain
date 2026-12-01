"""Uji BERPASANGAN (McNemar) antara dua model pada ujian yang sama.

KENAPA BERPASANGAN, BUKAN UJI PROPORSI BIASA
--------------------------------------------
Dua model diuji di 3770 soal yang SAMA PERSIS. Sebagian besar soal dijawab sama oleh
keduanya -- benar bersama atau salah bersama -- dan soal-soal itu tidak membawa
informasi apa pun tentang MANA yang lebih baik. Uji proporsi tak-berpasangan
memperlakukan kedua sampel seolah independen, jadi ia menghitung derau yang sudah
saling menghapus, dan hasilnya terlalu konservatif.

McNemar hanya memandang soal yang DIBEDAKAN: benar di A tapi salah di B (b), dan
sebaliknya (c). Di bawah hipotesis nol "kedua model sama", tiap soal yang dibedakan
punya peluang 50-50 jatuh ke b atau ke c -- jadi ini uji binomial sederhana.

Ini koreksi atas kesalahan yang pernah kubuat di proyek ini: "lantai derau 1,58"
dulu kupakai sebagai AMBANG signifikansi, padahal ia cuma ~1 simpangan baku.

Pakai: python uji_berpasangan.py <dump_A> <dump_B> <val.bin> [nama_A] [nama_B]
"""
import struct
from fractions import Fraction
import sys


def baca_label(path):
    """Label benar per blok dari berkas ALCOCOK1 (lihat muat_bin di nilai_semantik_gpu.cu)."""
    d = open(path, "rb").read()
    if d[:8] != b"ALCOCOK1":
        raise SystemExit("format salah: %s" % path)
    pos = 8
    n_blok = struct.unpack_from("<I", d, pos)[0]
    pos += 4
    label = []
    for _ in range(n_blok):
        nk, lb = d[pos], d[pos + 1]
        pos += 2
        label.append(lb)
        for _ in range(nk + 1):            # 1 kueri + nk kandidat
            n = struct.unpack_from("<H", d, pos)[0]
            pos += 2 + 2 * n
    return label


def baca_dump(path):
    """Dump = deretan digit argmax, satu digit per blok."""
    t = "".join(open(path, encoding="utf-8").read().split())
    return [int(c) for c in t]


def binom_dua_sisi(b, c):
    """p dua sisi untuk Binom(b+c, 0.5). Eksak, bilangan bulat besar.

    WAJIB bilangan bulat, bukan float: di n~1100, C(n, n/2) sekitar 10^330 dan itu
    MELIMPAH dari jangkauan double (maks ~1,8e308) jadi inf. Versi float pertama
    berkas ini melakukannya dan mengembalikan p = 1 untuk selisih 3,3 simpangan baku --
    yaitu "tidak ada beda" untuk hasil yang sebenarnya sangat nyata. Python punya
    bilangan bulat presisi-takhingga, jadi pembilang dan penyebut dihitung utuh dan
    baru dibagi di akhir lewat Fraction.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    total = 0                               # sum C(n, i) untuk i = 0..k, EKSAK
    koef = 1                                # C(n, 0)
    for i in range(0, k + 1):
        if i > 0:
            koef = koef * (n - i + 1) // i
        total += koef
    p = float(Fraction(2 * total, 1 << n))
    return min(1.0, p)


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    pa, pb, pval = sys.argv[1], sys.argv[2], sys.argv[3]
    na = sys.argv[4] if len(sys.argv) > 4 else "A"
    nb = sys.argv[5] if len(sys.argv) > 5 else "B"

    label = baca_label(pval)
    da, db = baca_dump(pa), baca_dump(pb)
    if not (len(label) == len(da) == len(db)):
        raise SystemExit("panjang beda: label %d, %s %d, %s %d"
                         % (len(label), na, len(da), nb, len(db)))
    n = len(label)

    # Dump 1-indeks atau 0-indeks? Ditentukan dari data, bukan diasumsikan: offset yang
    # benar adalah yang menghasilkan akurasi masuk akal. Salah tebak di sini akan
    # menghasilkan angka yang terlihat wajar tapi keliru total.
    off = 1 if min(da + db) >= 1 and max(da + db) >= 3 else 0
    ba = [da[i] - off == label[i] for i in range(n)]
    bb = [db[i] - off == label[i] for i in range(n)]

    akur_a = 100.0 * sum(ba) / n
    akur_b = 100.0 * sum(bb) / n

    keduanya = sum(1 for i in range(n) if ba[i] and bb[i])
    hanya_a = sum(1 for i in range(n) if ba[i] and not bb[i])
    hanya_b = sum(1 for i in range(n) if bb[i] and not ba[i])
    tak_satu = n - keduanya - hanya_a - hanya_b

    p = binom_dua_sisi(hanya_a, hanya_b)

    print("Ujian    : %s (%d soal), offset dump = %d" % (pval, n, off))
    print("")
    print("  %-22s : %.1f%%  (%d benar)" % (na, akur_a, sum(ba)))
    print("  %-22s : %.1f%%  (%d benar)" % (nb, akur_b, sum(bb)))
    print("  selisih                : %+.1f poin" % (akur_a - akur_b))
    print("")
    print("TABEL BERPASANGAN")
    print("  benar di keduanya      : %d" % keduanya)
    print("  benar HANYA di %-8s: %d" % (na, hanya_a))
    print("  benar HANYA di %-8s: %d" % (nb, hanya_b))
    print("  salah di keduanya      : %d" % tak_satu)
    print("")
    print("  soal yang membedakan   : %d dari %d (%.1f%%)"
          % (hanya_a + hanya_b, n, 100.0 * (hanya_a + hanya_b) / n))
    print("  McNemar p (dua sisi)   : %.3g" % p)
    print("  putusan                : %s"
          % ("BEDA NYATA (p < 0.05)" if p < 0.05 else "TIDAK bisa dibedakan dari derau"))


if __name__ == "__main__":
    main()
