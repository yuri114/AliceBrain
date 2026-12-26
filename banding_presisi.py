"""Bandingkan dump gradien uji_presisi.exe (26 Des 2026; versi umum dari build_uji/m12/banding.py, menerima path berkas).

Pakai: python banding_presisi.py <acuan.bin> <pembanding.bin> [pembanding2.bin ...]
Cetak median galat relatif per kelompok parameter, jumlah tensor yang IDENTIK BIT dgn acuan, dan beda loss maksimum.
Engine produksi: 272 dari 320 tensor identik bit antar-run (sisanya memakai penjumlahan atomik).
"""
import collections
import os
import struct
import sys

import numpy as np


def baca(p):
    d = {}
    with open(p, "rb") as f:
        while True:
            h = f.read(4)
            if not h:
                break
            n, = struct.unpack("<I", h)
            nm = f.read(n).decode()
            k, = struct.unpack("<Q", f.read(8))
            d[nm] = np.frombuffer(f.read(8 * k), "<f8")
    return d


if len(sys.argv) < 3:
    sys.exit(__doc__)
A = baca(sys.argv[1])
nama = [os.path.basename(p) for p in sys.argv[2:]]
X = {n: baca(p) for n, p in zip(nama, sys.argv[2:])}
grp = lambda k: k.split("/", 1)[1].split(".")[-1] if "/" in k else k
r = collections.defaultdict(lambda: collections.defaultdict(list))
identik = {n: 0 for n in X}
total = 0
for k in A:
    if k.endswith("loss"):
        continue
    total += 1
    nA = np.linalg.norm(A[k])
    for n in X:
        identik[n] += int(np.array_equal(A[k], X[n][k]))
        r[grp(k)][n].append(np.linalg.norm(A[k] - X[n][k]) / nA)
print("acuan %s; %-14s" % (os.path.basename(sys.argv[1]), "parameter") + "".join("%14s" % n[:13] for n in X))
for g in r:
    print("%-26s" % g + "".join("%14.2e" % np.median(r[g][n]) for n in X))
la = np.array([A[k][0] for k in A if k.endswith("loss")])
for n in X:
    lb = np.array([X[n][k][0] for k in X[n] if k.endswith("loss")])
    print("%s: tensor identik bit %d/%d, loss beda maks %.2e" % (n, identik[n], total, abs(la - lb).max()))
