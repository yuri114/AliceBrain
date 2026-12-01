"""ABLASI: korpus pretraining dengan relasi kueri->jawaban DIRUSAK, bahasa UTUH.

PERTANYAAN YANG DIJAWAB
-----------------------
Pretraining di korpus dialog menaikkan langit-langit tugas semantik +2,8 poin
(58,1% -> 60,9%). Itu tuas pertama yang berhasil menggerakkannya. Tapi kita belum
tahu +2,8 itu datang dari MANA, dan jawabannya menentukan korpus berikutnya:

  (a) dari BAHASA saja -- tata bahasa, kolokasi, bentuk kalimat yang wajar.
      Kalau begitu, korpus subtitle 660 MB layak dicoba: ia bahasa Indonesia yang
      sah, dan jumlah tokennya puluhan kali lipat.

  (b) dari RELASI lintas-baris -- "kalimat seperti apa yang wajar menyusul kalimat
      ini". Kalau begitu, subtitle justru akan mengecewakan, karena relasi itulah
      yang rusak di sana (baris N+1 sering bukan jawaban dari baris N; dua anotator
      independen menemukan ~20% soal subtitle tidak punya jawaban benar).
      Yang perlu diperbesar berarti korpus DIALOG, bukan diganti.

Menjalankan subtitle 660 MB langsung untuk mencari tahu itu mahal. Ablasi ini
menjawabnya lebih dulu dengan biaya yang sama dengan pretraining yang sudah jalan.

CARA MERUSAKNYA -- kenapa acak-jawaban, bukan acak-semua
--------------------------------------------------------
Baris JAWABAN diacak DI ANTARA SESAMA JAWABAN, baris kueri tidak disentuh.

Kalau semua baris diacak bercampur, kueri bisa mendarat di posisi jawaban dan
sebaliknya -- itu merusak DUA hal sekaligus (relasi DAN distribusi posisi), jadi
hasilnya tidak bisa ditafsirkan. Dengan mengacak jawaban saja:

  - baris 1 tetap berupa ucapan-pembuka, baris 2 tetap berupa ucapan-balasan
  - panjang, gaya, dan distribusi token per posisi TIDAK berubah
  - yang berubah HANYA: jawabannya bukan jawaban dari kueri di atasnya

Itu persis bentuk cacat subtitle, disimulasikan di domain yang sama.

YANG DIJAGA TETAP SAMA
----------------------
  - jumlah token identik (baris yang sama, cuma urutannya ditukar)
  - jumlah byte identik -- diperiksa di akhir, dan ini pemeriksaan yang KERAS:
    kalau byte berbeda, ada yang berubah selain urutan, dan seluruh perbandingan
    jadi tidak sah
  - tanpa titik-tetap: tidak ada jawaban yang kebetulan kembali ke kueri aslinya
  - kebocoran: tidak perlu diperiksa ulang, sumbernya sudah disaring di
    buat_teks_pretrain.py dan mengacak urutan tidak memasukkan pasangan baru

VALIDASI PRETRAINING ikut diacak dengan cara yang sama, supaya perplexity dipantau
di distribusi yang SAMA dengan yang dilatih. Akibatnya: ppl antar-lengan TIDAK bisa
dibandingkan langsung. Ukuran hasil yang sah cuma satu -- akurasi tugas semantik
di hilir, diuji BERPASANGAN.

Pakai: python buat_teks_pretrain_acak.py
"""
import os
import random

DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(DIR, "..", "data"))
PASANGAN = (
    (os.path.join(DATA, "pretrain_dialog.txt"),
     os.path.join(DATA, "pretrain_dialog_acak.txt")),
    (os.path.join(DATA, "pretrain_dialog_val.txt"),
     os.path.join(DATA, "pretrain_dialog_val_acak.txt")),
)

CR_LF = bytes([13, 10])
LF = bytes([10])


def baca_blok(path):
    """Kembalikan (daftar pasangan, pemisah baris) -- MODE BINER.

    Wajib biner: berkas sumber ber-CRLF (ditulis Python teks-mode di Windows).
    Membaca teks lalu menulis LF akan memendekkan korpus ~470 KB DAN mengubah
    tokenisasinya, jadi lengan ablasi tidak lagi berbeda cuma pada urutan -- dan
    seluruh perbandingan runtuh tanpa satu pun pesan galat. Pemisahnya dideteksi
    dari isi berkas, bukan diasumsikan.
    """
    d = open(path, "rb").read()
    sep = CR_LF if CR_LF in d else LF
    out = []
    for b in d.split(sep + sep):
        baris = b.split(sep)
        if len(baris) >= 2 and baris[0].strip() and baris[1].strip():
            out.append((baris[0], baris[1]))
    return out, sep


def acak_tanpa_titik_tetap(n, rnd):
    """Permutasi tanpa p[i] == i.

    Titik-tetap berarti sebuah jawaban kembali ke kueri aslinya -- yaitu pasangan
    yang TIDAK jadi rusak. Beberapa lolos tidak fatal di n ratusan ribu, tapi
    dibersihkan saja supaya lengan ablasi bisa disebut "relasi dirusak seluruhnya"
    tanpa catatan kaki.
    """
    if n < 2:
        return list(range(n))
    p = list(range(n))
    rnd.shuffle(p)
    tetap = [i for i in range(n) if p[i] == i]
    # Sisa titik-tetap ditukar ke tetangganya, bukan diacak ulang dari nol.
    for i in tetap:
        j = (i + 1) % n
        p[i], p[j] = p[j], p[i]
    if any(p[i] == i for i in range(n)):
        raise RuntimeError("masih ada titik-tetap sesudah perbaikan")
    return p


def main():
    rnd = random.Random(31337)
    semua_sama = True
    for sumber, tujuan in PASANGAN:
        blok, sep = baca_blok(sumber)
        n = len(blok)
        p = acak_tanpa_titik_tetap(n, rnd)

        with open(tujuan, "wb") as f:
            for i in range(n):
                f.write(blok[i][0] + sep + blok[p[i]][1] + sep + sep)

        b_lama = os.path.getsize(sumber)
        b_baru = os.path.getsize(tujuan)
        cocok = (b_lama == b_baru)
        semua_sama = semua_sama and cocok
        print("%s -> %s" % (os.path.basename(sumber), os.path.basename(tujuan)))
        print("   %d pasangan | pemisah %s | byte %d vs %d  %s"
              % (n, "CRLF" if sep == CR_LF else "LF", b_lama, b_baru,
                 "SAMA" if cocok else "BEDA <-- ada yang berubah selain urutan"))
        print("   titik-tetap: %d (harus 0)" % sum(1 for i in range(n) if p[i] == i))

    if not semua_sama:
        raise SystemExit("BERHENTI: ukuran byte tidak identik, ablasi tidak sah")
    print("\nOK: kedua lengan berbeda HANYA pada pasangan kueri-jawaban.")


if __name__ == "__main__":
    main()
