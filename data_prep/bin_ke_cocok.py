"""Pulihkan teks format `cocok` DARI biner ALCOCOK1 (kebalikan dump_cocok.exe).

KENAPA ADA
----------
23 Sep 2026: `data/val_xpersona.txt` ternyata TIDAK cocok dengan `data/xpersona_val.bin`.
Jumlah bloknya sama (3.770), pasangan tanya-jawabnya sama, tapi label berbeda di 67,6%
posisi -- persis angka kebetulan untuk label acak. Pengecoh dan posisi jawaban benarnya
diundi ulang.

Sebabnya stempel waktu:
    xpersona_val.bin   18 Sep 10:17   <- ujian yang dipakai SEMUA angka sejak itu
    val_xpersona.txt   18 Sep 21:09   <- dibangun ulang 11 jam kemudian

buat_korpus_xpersona.py menyaring data LATIH lebih dulu dengan generator acak yang sama,
jadi begitu filternya berubah, status acaknya bergeser sebelum ujian ditulis, dan
pengecoh ujiannya ikut berubah. Tidak ada galat, tidak ada peringatan.

Ketahuan cuma karena uji_hibrida.py / dump_hibrida.py membandingkan label .txt dan .bin
satu per satu sebelum menghitung apa pun.

KENAPA BUKAN MEMBANGUN ULANG BINERNYA
-------------------------------------
Itu mengganti UJIANNYA. Semua angka sejak 18 Sep -- patokan 46,4%, rekor 64,7%, setiap
uji berpasangan -- diukur di biner itu. Membangunnya ulang dari teks yang sekarang membuat
seluruh penggaris itu berhenti berlaku. Yang benar: pulihkan teksnya DARI biner.

POTONGAN 64 TOKEN -- dan kenapa dev juga harus lewat sini
---------------------------------------------------------
dump_cocok memotong tiap urutan di MAKS=64 token, jadi teks hasil dekode adalah teks yang
MODEL lihat, bisa sedikit lebih pendek dari aslinya. Kalau fitur leksikal di dev dihitung
dari teks utuh sementara di ujian dari teks terpotong, keduanya berhenti mengukur hal yang
sama, dan w yang dipilih di dev tidak lagi berlaku di ujian.

Jadi DEV dan UJIAN keduanya dipulihkan lewat berkas ini -- satu jalur, identik.

Pakai: python bin_ke_cocok.py <masukan.bin> <vocab.bpe> <keluaran.txt>
"""
import struct
import sys


def muat_vocab(path):
    """Sama persis dengan bpe::muat_vocab: i32 n, lalu per token i32 panjang + byte."""
    d = open(path, "rb").read()
    pos = 0
    n = struct.unpack_from("<i", d, pos)[0]
    pos += 4
    vocab = []
    for _ in range(n):
        ln = struct.unpack_from("<i", d, pos)[0]
        pos += 4
        vocab.append(d[pos:pos + ln])
        pos += ln
    return vocab


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    p_bin, p_vocab, p_out = sys.argv[1:]
    vocab = muat_vocab(p_vocab)

    d = open(p_bin, "rb").read()
    if d[:8] != b"ALCOCOK1":
        raise SystemExit("format salah: %s" % p_bin)
    pos = 8
    n_blok = struct.unpack_from("<I", d, pos)[0]
    pos += 4

    def urutan():
        nonlocal pos
        n = struct.unpack_from("<H", d, pos)[0]
        pos += 2
        ids = struct.unpack_from("<%dH" % n, d, pos)
        pos += 2 * n
        # decode = gabungkan byte tiap token (bpe::decode). Baris baru di dalam urutan
        # akan merusak format `cocok` yang berbasis baris, jadi diganti spasi.
        teks = b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
        return teks.replace("\r", " ").replace("\n", " ").strip(), n

    penuh = 0
    total = 0
    with open(p_out, "w", encoding="utf-8", newline="\n") as f:
        for _ in range(n_blok):
            nk, lb = d[pos], d[pos + 1]
            pos += 2
            q, nq = urutan()
            kand = []
            for _ in range(nk):
                c, nc = urutan()
                kand.append(c)
                penuh += (nc >= 64)
                total += 1
            penuh += (nq >= 64)
            total += 1
            f.write(">> " + q + "\n")
            for c in kand:
                f.write("- " + c + "\n")
            f.write("<< " + str(lb + 1) + "\n\n")

    print("dipulihkan: %s -> %s (%d blok)" % (p_bin, p_out, n_blok))
    print("  urutan yang MENTOK di 64 token (terpotong): %d dari %d (%.2f%%)"
          % (penuh, total, 100.0 * penuh / total))


if __name__ == "__main__":
    main()
