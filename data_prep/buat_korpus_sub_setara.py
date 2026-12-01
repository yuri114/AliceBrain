"""Memotong korpus subtitle agar JUMLAH TOKEN-nya setara korpus light novel.

KENAPA ADA
----------
Perbandingan isi korpus sejauh ini selalu timpang ukurannya: subtitle 200 MB lawan LN
90,9 MB. Akibatnya hasil "seri" di kata karangan (subtitle 8,5% lawan LN 6,6-7,6%) selalu
bisa dibantah dua arah -- LN dibebani data 2,4x lebih sedikit, atau justru diuntungkan
karena kosakatanya lebih sempit.

Berkas ini menutup celah itu dengan membuat korpus subtitle berukuran setara.

MENYAMAKAN TOKEN, BUKAN BYTE
----------------------------
Kompresi BPE kedua korpus berbeda: light novel ~3,53 byte/token, subtitle ~3,31. Jadi
90,9 MB subtitle akan menghasilkan ~27,5 juta token, sedangkan LN 90,9 MB cuma 25,7 juta.
Menyamakan byte berarti memberi subtitle 7% token lebih banyak.

Yang dilihat model adalah TOKEN, jadi itu yang disamakan. Target byte dihitung mundur dari
target token memakai rasio yang terukur dari cache token yang sudah ada.

VALIDASI SENGAJA TIDAK DIUBAH
-----------------------------
Tetap `val_sederhana.txt`, berkas yang tidak pernah disentuh sejak awal proyek. Akibatnya
run ini langsung masuk ke tangga d256 yang sudah ada:

    20 MB   -> 34,1
    ~85 MB  -> ?        <- yang diisi run ini
    200 MB  -> 31,4
    659,7 MB-> 31,3

Jadi satu run menjawab DUA hal: di mana 85 MB duduk di tangga subtitle, DAN bagaimana
subtitle dibanding LN pada jumlah token yang sama (lewat kata karangan, bukan perplexity --
validasinya beda berkas, jadi perplexity tetap tidak sebanding lintas korpus).

DISIPLIN POTONGAN
-----------------
Dipotong dari AWAL `train_200mb.txt`, yang sendiri adalah awalan byte-identik dari
`train_besar.txt`. Jadi korpus ini awalan dari korpus yang sama -- pola yang sudah dipakai
sejak `buat_korpus_besar.py`, supaya tidak ada perbedaan tersembunyi selain jumlahnya.
Pemotongan dilakukan di batas baris, tidak pernah memotong kalimat di tengah.

CARA PAKAI
----------
    python buat_korpus_sub_setara.py
    python buat_korpus_sub_setara.py --token 25722156   # target token lain
"""
import argparse
import io
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(SCRIPT_DIR, "..", "data")

SUMBER = os.path.join(DATA, "train_200mb.txt")
KELUAR = os.path.join(DATA, "train_sub_setara.txt")

# Token yang harus disamai: hasil tokenisasi train_ln.txt, dibaca dari log_ln_saja.txt
# ("25722156 token training"). Bukan taksiran -- angka yang benar-benar dilaporkan train_gpu.
TARGET_TOKEN = 25722156

# TokenId di cache = 4 byte. Dipakai untuk menghitung rasio byte/token korpus subtitle
# dari cache yang SUDAH ADA, jadi rasionya terukur bukan diasumsikan.
BYTE_PER_TOKEN_ID = 4


def rasio_byte_per_token(path_teks, path_cache):
    """byte teks per token, diukur dari cache token yang sudah ada."""
    if not (os.path.exists(path_teks) and os.path.exists(path_cache)):
        return None
    b_teks = os.path.getsize(path_teks)
    n_token = (os.path.getsize(path_cache) - 64) // BYTE_PER_TOKEN_ID  # 64 = perkiraan header
    if n_token <= 0:
        return None
    return b_teks / n_token, n_token


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", type=int, default=TARGET_TOKEN)
    a = ap.parse_args()

    if not os.path.exists(SUMBER):
        raise SystemExit("tidak ada: %s" % SUMBER)

    print("Target token : %d  (dari log_ln_saja.txt, bukan taksiran)\n" % a.token)

    r = rasio_byte_per_token(SUMBER, SUMBER + ".tok")
    if r is None:
        print("Cache token subtitle tidak ada -- memakai rasio cadangan 3,31 byte/token")
        bpt = 3.31
    else:
        bpt, n_tok_sumber = r
        print("Rasio terukur dari cache yang ada:")
        print("  %s : %.1f MB / %d token = %.3f byte/token"
              % (os.path.basename(SUMBER), os.path.getsize(SUMBER) / 2**20,
                 n_tok_sumber, bpt))

    target_byte = int(a.token * bpt)
    print("\nTarget byte  : %.1f MB" % (target_byte / 2**20))

    if target_byte > os.path.getsize(SUMBER):
        raise SystemExit("sumber terlalu kecil (%.1f MB) untuk target %.1f MB"
                         % (os.path.getsize(SUMBER) / 2**20, target_byte / 2**20))

    # Salinan BINER, bukan mode teks. Versi pertama skrip ini memakai mode teks dengan
    # errors="ignore" dan newline="\n" -- dan itu MENGUBAH BYTE: sumbernya ber-CRLF
    # (68.191 kemunculan di 2 MB pertama saja), lalu ditulis ulang jadi LF. Beda muncul
    # di byte ke-16, dan verifikasi awalan langsung gagal.
    #
    # Itu bukan soal kerapian: korpus pembanding (train_200mb, train_besar) semuanya CRLF,
    # jadi model sebelumnya melihat teks yang mengandung \r. Mengganti akhir baris mengubah
    # byte yang masuk BPE, yaitu persis perbedaan tersembunyi yang disiplin awalan
    # byte-identik ada untuk mencegahnya.
    with io.open(SUMBER, "rb") as f_in:
        blok = f_in.read(target_byte)
    potong = blok.rfind(b"\n")          # potong di batas baris, jangan di tengah kalimat
    if potong < 0:
        raise SystemExit("tidak menemukan batas baris dalam target byte")
    blok = blok[:potong + 1]
    with io.open(KELUAR, "wb") as f_out:
        f_out.write(blok)
    ditulis = len(blok)
    n_baris = blok.count(b"\n")

    print("\n-> %s" % KELUAR)
    print("   %.1f MB, %d baris" % (ditulis / 2**20, n_baris))
    print("   taksiran token: %.2f juta (%.1f%% dari target)"
          % (ditulis / bpt / 1e6, 100.0 * (ditulis / bpt) / a.token))

    # Verifikasi disiplin awalan: korpus ini HARUS awalan byte-identik dari sumbernya.
    with io.open(SUMBER, "rb") as fa, io.open(KELUAR, "rb") as fb:
        a_awal = fa.read(ditulis)
        b_awal = fb.read()
    print("\nVerifikasi awalan byte-identik dengan %s: %s"
          % (os.path.basename(SUMBER), "COCOK" if a_awal == b_awal else "GAGAL"))
    print("Validasi TIDAK diubah: tetap data/val_sederhana.txt")


if __name__ == "__main__":
    main()
