"""Q2 (25 Des 2026): FORMAT SIMPAN TERKUANTISASI "ALQUANT1" -- model jadi disimpan sungguhan dlm 8/4-bit, bukan simulasi.

Skema & rumus SAMA PERSIS dgn kuantisasi_simulasi.py (Q1): hasil dekuantisasi = tensor `bangun()` bit-per-bit, jadi angka set
kontrol Q1 (i8sc t4 -0,0003; campuran t4 +0,0052) berlaku utk berkas ini apa adanya. Engine (engine/model.hpp muat_model)
mengenali magic dan mendekuantisasi saat muat -> semua alat (skor_sft_gpu*, generate_*) langsung bisa memakai berkas ini.

Pakai:
  python kuantisasi_simpan.py tulis <ckpt.bin> <keluar.alq> <konf>   konf = i8sc | campuran (konfigurasi UJIAN Q1) | f16
  python kuantisasi_simpan.py cek   <ckpt.bin> <berkas.alq> <konf>   dekode Python lawan bangun() -- harus identik bit

Format (little-endian): b"ALQUANT1" | 6 x int32 cfg | per tensor (urutan daftar_parameter):
  u8 kode: 0 = f16 (n x u16) | 1 = simetris | 2 = asimetris | 3 = emb pecah
  kode 1/2: u8 k, u8 sumbu_masukan, u32 g (0 = satu kelompok per kanal), u32 n_keluar, u32 n_masuk, skala f16 [n_keluar x ng],
            (kode 2: min f16 [n_keluar x ng]), kode bilangan k-bit dipadatkan LSB-dulu, kanal-mayor (n_keluar x n_masuk).
            simetris: q = kode - qm, nilai = q * s ; asimetris: nilai = lo + kode * s (urutan operasi = numpy Q1).
  kode 3: u32 n_baris, bitmap baris "atas" (ceil(n/8) byte, LSB-dulu), lalu dua sub-tensor (atas, sisa) masing2 kode 1/2.
"""
import json
import struct
import sys

import numpy as np

import kuantisasi_simulasi as ks

MAGIC = b"ALQUANT1"


def konf_dari(nama):
    if nama in ("i8sc", "f16", "i4a64"):
        return {"bawaan": nama}
    if nama == "campuran":
        return json.load(open(ks.OUT + "/ujian_dpo3_k5_L4d356.json"))["campuran"]["konf"]   # konfigurasi yg lolos UJIAN Q1
    raise SystemExit("konf tak dikenal: " + nama)


def kode_kelompok(X, k, asim, g):
    """Sama dgn ks.kuant_kelompok, tapi mengembalikan kode bilangan, skala, min. X (n_keluar, n_masuk)."""
    n_out, n_in = X.shape
    g0 = g
    g = n_in if g == 0 else g
    ng = -(-n_in // g)
    G = np.pad(X, ((0, 0), (0, ng * g - n_in)), constant_values=np.nan).reshape(n_out, ng, g)
    with np.errstate(invalid="ignore", divide="ignore"):
        if asim:
            lo, hi = np.nanmin(G, 2, keepdims=True), np.nanmax(G, 2, keepdims=True)
            lv = 2 ** k - 1
            s = ks.f16((hi - lo) / lv); lo = ks.f16(lo); s[s == 0] = 1.0
            Q = np.clip(np.round((G - lo) / s), 0, lv)
            R = lo + Q * s
            kode = Q
        else:
            qm = 2 ** (k - 1) - 1
            s = ks.f16(np.nanmax(np.abs(G), 2, keepdims=True) / qm); s[s == 0] = 1.0
            Q = np.clip(np.round(G / s), -qm, qm)
            R = Q * s
            kode = Q + qm
            lo = None
    kode = kode.reshape(n_out, ng * g)[:, :n_in].astype(np.int64)
    R = R.reshape(n_out, ng * g)[:, :n_in]
    return kode, s.reshape(n_out, ng), (lo.reshape(n_out, ng) if asim else None), R, g0


def padat(kode, k):
    """kode (n,) bilangan 0..2^k-1 -> byte, LSB-dulu."""
    bit = ((kode[:, None] >> np.arange(k)) & 1).astype(np.uint8).reshape(-1)
    return np.packbits(bit, bitorder="little").tobytes()


def tulis_skema(f, A, ax, skema):
    m = ks.re.fullmatch(r"i(\d)([sa])(\d+|c)", skema)
    k, asim, g = int(m.group(1)), m.group(2) == "a", 0 if m.group(3) == "c" else int(m.group(3))
    X = A.T if ax == 0 else A
    kode, s, lo, R, g0 = kode_kelompok(X, k, asim, g)
    f.write(struct.pack("<BBBIII", 2 if asim else 1, k, ax, g0, X.shape[0], X.shape[1]))
    f.write(s.astype("<f2").tobytes())
    if asim:
        f.write(lo.astype("<f2").tobytes())
    f.write(padat(kode.reshape(-1), k))
    return R.T if ax == 0 else R


def tulis(ckpt, keluar, konf):
    kepala, tensor = ks.baca_ckpt(ckpt)
    hasil = []
    with open(keluar + ".tmp", "wb") as f:
        f.write(MAGIC + kepala)
        for kel, nama, A, ax in tensor:
            sk = "f16" if kel == "vektor" else konf.get(kel, konf["bawaan"])
            if sk == "f16":
                f.write(struct.pack("<B", 0)); f.write(A.astype("<f2").tobytes()); hasil.append(ks.f16(A))
            elif sk.startswith("pecah:"):
                _, c, sA, sB = sk.split(":")
                fr = ks.frek_token(A.shape[0]); urut = np.argsort(-fr, kind="stable")
                n_atas = int(np.searchsorted(np.cumsum(fr[urut]) / fr.sum(), float(c)) + 1)
                atas = np.zeros(A.shape[0], bool); atas[urut[:n_atas]] = True
                f.write(struct.pack("<BI", 3, A.shape[0])); f.write(np.packbits(atas, bitorder="little").tobytes())
                R = np.empty_like(A)
                R[atas] = tulis_skema(f, A[atas], 1, sA)
                R[~atas] = tulis_skema(f, A[~atas], 1, sB)
                hasil.append(R)
            elif sk.startswith("i"):
                hasil.append(tulis_skema(f, A, ax, sk))
            else:
                raise SystemExit("skema tak didukung format: " + sk)
    ks.os.replace(keluar + ".tmp", keluar)
    return hasil


# ------------------------------------------------------------------ pembaca acuan (Python), dipakai `cek`
def baca(p):
    b = open(p, "rb").read(); assert b[:8] == MAGIC
    cfg = tuple(struct.unpack("<6i", b[8:32])); i = 32
    lay = ks.tata_letak(cfg); out = []

    def sub(i):
        kode, k, ax, g, n_out, n_in = struct.unpack("<BBBIII", b[i:i + 15]); i += 15
        g = n_in if g == 0 else g; ng = -(-n_in // g)
        s = np.frombuffer(b[i:i + 2 * n_out * ng], "<f2").astype(np.float64).reshape(n_out, ng); i += 2 * n_out * ng
        if kode == 2:
            lo = np.frombuffer(b[i:i + 2 * n_out * ng], "<f2").astype(np.float64).reshape(n_out, ng); i += 2 * n_out * ng
        nb = -(-n_out * n_in * k // 8)
        bit = np.unpackbits(np.frombuffer(b[i:i + nb], np.uint8), bitorder="little")[:n_out * n_in * k].reshape(-1, k)
        q = (bit.astype(np.int64) << np.arange(k)).sum(1).reshape(n_out, n_in); i += nb
        kel = np.arange(n_in) // g
        if kode == 1:
            R = (q - (2 ** (k - 1) - 1)) * s[:, kel]
        else:
            R = lo[:, kel] + q * s[:, kel]
        return (R.T if ax == 0 else R), i

    for kel, nama, sh, ax in lay:
        kode = b[i]
        if kode == 0:
            n = sh[0] * sh[1]; out.append(np.frombuffer(b[i + 1:i + 1 + 2 * n], "<f2").astype(np.float64).reshape(sh)); i += 1 + 2 * n
        elif kode == 3:
            n, = struct.unpack("<I", b[i + 1:i + 5]); i += 5
            atas = np.unpackbits(np.frombuffer(b[i:i + -(-n // 8)], np.uint8), bitorder="little")[:n].astype(bool); i += -(-n // 8)
            R = np.empty(sh); R[atas], i = sub(i); R[~atas], i = sub(i); out.append(R)
        else:
            R, i = sub(i); out.append(R)
    assert i == len(b), "sisa byte %d" % (len(b) - i)
    return cfg, out


def main():
    a = sys.argv[1:]
    if len(a) != 4 or a[0] not in ("tulis", "cek"):
        raise SystemExit(__doc__)
    konf = konf_dari(a[3])
    if a[0] == "tulis":
        tulis(a[1], a[2], konf)
        n = ks.n_param(ks.baca_ckpt(a[1])[1]); ukuran = ks.os.path.getsize(a[2])
        print("%s: %d byte = %.3f byte/param (%d param)" % (a[2], ukuran, ukuran / n, n))
    else:
        _, tensor = ks.baca_ckpt(a[1])
        acuan, _, _ = ks.bangun(tensor, konf)
        _, dek = baca(a[2])
        beda = sum(int(not np.array_equal(x, y)) for x, y in zip(acuan, dek))
        print("tensor beda dgn bangun(): %d / %d" % (beda, len(acuan)))
        sys.exit(1 if beda else 0)


if __name__ == "__main__":
    main()
