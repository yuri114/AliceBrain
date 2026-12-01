"""Membangun korpus DIALOG bertanda giliran dari korpus subtitle -- bahan tahap 2a.

KENAPA ADA
----------
Uji 2 Sep 2026 membuktikan korpus 20 -> 200 MB menurunkan perplexity 7,9% (34,1 -> 31,4)
DAN menyamai model kedalaman-4 hanya dengan kedalaman 1. Tapi kemampuan MENJAWAB sama
sekali tidak berubah: "Siapa nama kamu?" tetap dibalas kalimat subtitle yang tidak nyambung.

Sebabnya bukan jumlah data. Model tidak pernah melihat pasangan tanya->jawab sebagai SATU
UNIT dengan batas giliran yang jelas. Di korpus mentah, pertanyaan dan tanggapannya cuma
dua baris berurutan -- tidak ada yang menandai bahwa baris kedua adalah RESPONS terhadap
baris pertama, dan bukan sekadar kalimat berikutnya.

Bahannya sendiri melimpah: 18,1% baris subtitle diakhiri "?", dan baris sesudahnya umumnya
tanggapannya. Di korpus penuh itu jutaan pasangan alami, gratis.

PENANDA GILIRAN
---------------
    >> baris pertanyaan
    << baris tanggapan

Terverifikasi 2 Sep 2026: ">>" dan "<<" muncul NOL kali di seluruh 659,7 MB train_besar.txt
DAN di val_sederhana.txt, jadi model tidak mungkin mengira penanda ini teks biasa. Vocab BPE
terkunci di 8000 token sehingga token khusus tidak bisa ditambahkan -- penanda harus berupa
karakter biasa yang memang tidak terpakai.

BEDA DARI TANDA "-" YANG DULU DIBATALKAN
-----------------------------------------
Tanda "-" bawaan subtitle ditolak karena hanya ada di 10,3% baris dan artinya tidak
konsisten (51,8% berpasangan -- itu konvensi "dua pembicara dalam satu frame", bukan
penanda giliran). Penanda di sini KEBALIKANNYA: selalu ada, di setiap pasangan, dengan satu
arti. Konsistensi itulah yang membuatnya bisa dipelajari.

CARA PAKAI
----------
    python buat_korpus_dialog.py [sumber] [keluaran] [maks_pasangan] [maks_token]
    default: ../data/train_200mb.txt  ../data/train_dialog.txt  400000  120
"""
import os
import re
import sys

BYTE_PER_TOKEN = 3.27          # terukur: 21.639.503 byte / 6.616.716 token
MARK_Q = ">> "
MARK_A = "<< "


def periksa_penanda(path: str) -> None:
    """Penanda WAJIB tidak ada di sumber; kalau ada, seluruh sinyalnya jadi ambigu."""
    n1 = n2 = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(64 * 1024 * 1024)
            if not b:
                break
            n1 += b.count(b">>")
            n2 += b.count(b"<<")
    if n1 or n2:
        raise SystemExit(
            "GAGAL: penanda sudah muncul di %s ('>>' %d kali, '<<' %d kali).\n"
            "Pilih penanda lain -- penanda yang juga muncul sebagai teks biasa tidak bisa "
            "dipelajari sebagai batas giliran." % (path, n1, n2))
    print("  penanda '>>' dan '<<' terverifikasi NOL kali di %s" % os.path.basename(path))


def ekstrak(sumber: str, keluar: str, maks_pasangan: int, maks_token: int) -> int:
    """Ambil pasangan (baris berakhir '?', baris sesudahnya) dalam blok yang sama."""
    batas_byte = int(maks_token * BYTE_PER_TOKEN)
    n_pasang = 0
    n_lewat_panjang = 0
    n_lewat_batas_blok = 0
    sebelumnya = None                      # baris sebelumnya, None kalau awal blok

    with open(sumber, encoding="utf-8", errors="replace") as f, \
         open(keluar, "w", encoding="utf-8") as g:
        for baris in f:
            b = baris.strip()
            if not b:
                sebelumnya = None          # batas blok: adegan/film berganti
                continue
            # Pasangan hanya sah kalau baris SEBELUMNYA pertanyaan dan keduanya satu blok.
            # Tanpa syarat blok, pertanyaan di akhir satu film akan dipasangkan dengan
            # kalimat pembuka film lain -- pasangan yang tidak pernah ada di kenyataan.
            if sebelumnya is not None and sebelumnya.endswith("?"):
                teks = MARK_Q + sebelumnya + "\n" + MARK_A + b + "\n\n"
                if len(teks.encode("utf-8")) <= batas_byte:
                    g.write(teks)
                    n_pasang += 1
                    if n_pasang % 100000 == 0:
                        print("  %d pasangan..." % n_pasang, flush=True)
                    if n_pasang >= maks_pasangan:
                        break
                else:
                    n_lewat_panjang += 1
            elif sebelumnya is None:
                n_lewat_batas_blok += 0    # baris pertama blok: tidak ada pasangan
            sebelumnya = b

    print("  %d pasangan ditulis, %d dibuang karena melebihi %d token"
          % (n_pasang, n_lewat_panjang, maks_token))
    return n_pasang


def main():
    sumber = sys.argv[1] if len(sys.argv) >= 2 else "../data/train_200mb.txt"
    keluar = sys.argv[2] if len(sys.argv) >= 3 else "../data/train_dialog.txt"
    maks_pasangan = int(sys.argv[3]) if len(sys.argv) >= 4 else 400000
    maks_token = int(sys.argv[4]) if len(sys.argv) >= 5 else 120

    for p in (sumber,):
        if not os.path.exists(p):
            raise SystemExit("sumber tidak ada: %s" % p)

    print("sumber        : %s" % sumber)
    print("keluaran      : %s" % keluar)
    print("maks pasangan : %d, maks %d token per pasangan\n" % (maks_pasangan, maks_token))

    print("Verifikasi penanda:")
    periksa_penanda(sumber)
    print()

    print("Ekstraksi pasangan tanya-jawab:")
    n = ekstrak(sumber, keluar, maks_pasangan, maks_token)

    byte = os.path.getsize(keluar)
    print()
    print("Hasil : %.2f MB, %d pasangan -> %s" % (byte / 1048576, n, keluar))
    print("Token : ~%.1f juta (~%.0f token per pasangan)"
          % (byte / BYTE_PER_TOKEN / 1e6, byte / BYTE_PER_TOKEN / max(1, n)))
    print()
    print("Contoh 3 pasangan pertama:")
    with open(keluar, encoding="utf-8") as f:
        for i, b in enumerate(f):
            if i >= 9:
                break
            print("  " + b.rstrip())


if __name__ == "__main__":
    main()
