"""Korpus PENCOCOKAN MAKNA -- memisahkan "kurang data tugas" dari "tidak punya representasi makna".

PERTANYAAN YANG DIJAWAB
-----------------------
AliceBrain v2 (3 Sep 2026) mencapai 100% di kategori spesialis (format, rute, emosi) tapi
jalur ngobrol -- memilih balasan yang cocok dari 3 kandidat -- cuma 40% lawan acak 33%.
Praktis gagal.

Dua sebab yang belum terpisah:

  (a) DATA TUGAS TERLALU SEDIKIT. Perutean: klasifikasi 5 kelas, 100.000 contoh, 5.066
      bentuk -> 100%. Pencocokan ngobrol: tugas praktis terbuka, cuma 760 pasangan unik
      -> 40%. Bukan sedikit lebih sulit; jauh lebih sulit dengan data jauh lebih sedikit.

  (b) REPRESENTASI MAKNA DI MODEL DASAR LEMAH. Mencocokkan dua teks berdasarkan makna
      menuntut makna itu terwakili di dalam model. Model dasar menghasilkan kalimat fasih
      yang tidak nyambung -- tanda ia menangkap BENTUK bahasa, bukan ISI. Kalau begitu,
      tidak ada jumlah contoh yang menolong.

KORPUS INI MEMISAHKANNYA
------------------------
Tugasnya IDENTIK dengan ngobrol -- diberi satu baris, pilih kelanjutan yang benar dari 3
kandidat. Yang berbeda hanya JUMLAHNYA: 400.000 pasangan subtitle yang sudah ada, lawan
760 pasangan Alice.

  BISA belajar   -> penghambatnya jumlah data tugas. Obatnya memperbanyak pasangan, atau
                    melatih pencocokan umum dulu lalu menyetelnya ke Alice. Menaikkan
                    parameter belum tentu perlu.
  TETAP ~33%     -> representasi maknanya yang tidak ada. Barulah menaikkan ukuran model
                    dan pretraining jelas sasarannya.

DISIPLIN
--------
Posisi jawaban benar DIACAK. Ini penting: uji PILIH terdahulu (yang terbaca 98%) ternyata
SELALU menaruh jawaban benar di posisi pertama, sehingga bisa dilalui dengan aturan posisi
"salin kata sebelum 'atau'" tanpa memahami apa pun. Kekeliruan itu sempat membuat saya
menyimpulkan "memilih dari konteks sudah dikuasai" -- padahal yang terukur penyalinan
posisional. Di sini posisi diacak, jadi hanya makna yang bisa menolong.

Pengecoh diambil ACAK dari korpus (bukan dari adegan yang sama), berganti tiap contoh.

CARA PAKAI
----------
    python buat_korpus_cocok.py [n_contoh] [n_kandidat]     default 200000 3
"""
import os
import random
import sys

DIALOG = "../data/train_dialog.txt"
VAL_DIALOG = "../data/val_dialog.txt"
KELUAR_TRAIN = "../data/train_cocok.txt"
KELUAR_VAL = "../data/val_cocok.txt"
BYTE_PER_TOKEN = 3.27
MAKS_BYTE = int(120 * BYTE_PER_TOKEN)


def muat(path, maks=None):
    """(tanya, jawab) dari korpus dialog bertanda >> / <<."""
    keluar = []
    for blok in open(path, encoding="utf-8").read().split("\n\n"):
        baris = blok.strip().split("\n")
        if len(baris) < 2 or not baris[0].startswith(">> "):
            continue
        q, a = baris[0][3:].strip(), baris[1][3:].strip()
        # Kandidat harus pendek supaya tiga kandidat + pertanyaan muat di seq_len 128.
        if q and 8 <= len(a) <= 80:
            keluar.append((q, a))
        if maks and len(keluar) >= maks:
            break
    return keluar


def main():
    # Argumen path ditambahkan 14 Sep 2026 untuk uji SKALA DATA.
    #
    # BAHAYA YANG DITUTUP DI SINI. Versi sebelumnya menulis ke path TETAP, jadi membuat
    # korpus ukuran lain akan MENIMPA korpus 200.000 yang jadi dasar seluruh pengukuran
    # yang sudah ada. Lebih halus lagi: berkas validasi ikut dibuat ulang, dan karena RNG
    # dipakai bersama dengan loop data latih, val untuk n=150.000 TIDAK SAMA dengan val
    # untuk n=200.000 -- perbandingannya jadi tidak sah tanpa terlihat salah sedikit pun.
    #
    # Karena itu: val cuma ditulis kalau path-nya diminta EKSPLISIT. Untuk uji skala data,
    # berkas validasi yang lama dipakai apa adanya sehingga kedua run dinilai di ujian yang
    # SAMA PERSIS -- satu-satunya yang berubah jumlah data latihnya.
    n = int(sys.argv[1]) if len(sys.argv) >= 2 else 200000
    k = int(sys.argv[2]) if len(sys.argv) >= 3 else 3
    keluar_train = sys.argv[3] if len(sys.argv) >= 4 else KELUAR_TRAIN
    keluar_val = sys.argv[4] if len(sys.argv) >= 5 else (KELUAR_VAL if len(sys.argv) < 4 else "")
    # Sumber dialog jadi argumen ke-5 (15 Sep 2026) untuk memperbesar KOLAM pasangan unik.
    #
    # Uji skala data menunjukkan kurva MENDATAR di 87% cakupan kolam 387.130 pasangan
    # (42,3% -> 46,6% -> 50,7% -> 50,4%). Jadi yang mengikat bukan jumlah blok melainkan
    # jumlah pasangan UNIK yang tersedia. Batas itu ternyata bukan batas bahan: korpus
    # dialog lama dibuat dari train_200mb.txt dengan batas 400.000 pasangan, padahal
    # sumber penuhnya 659,7 MB dan menghasilkan 2,55 juta pasangan layak.
    #
    # WAJIB memakai sumber yang SUDAH DIBERSIHKAN dari kueri validasi. Korpus dialog mentah
    # memuat 5,3% pasangan validasi di dalamnya -- model akan melihat soal ujiannya sendiri
    # beserta jawabannya, dan akurasinya menggelembung ~2 poin tanpa terlihat salah.
    sumber_dialog = sys.argv[5] if len(sys.argv) >= 6 else DIALOG
    rnd = random.Random(42)

    train_p = muat(sumber_dialog)
    val_p = muat(VAL_DIALOG)
    print("Sumber dialog     : %s" % sumber_dialog)
    print("Pasangan tersedia : %d latih, %d uji (balasan 8-80 karakter)"
          % (len(train_p), len(val_p)))
    print("Bandingkan        : ngobrol Alice cuma 760 pasangan unik")
    print()

    bank_train = [a for _, a in train_p]
    bank_val = [a for _, a in val_p] + bank_train[:5000]

    def blok(item, bank):
        q, benar = item
        pengecoh = [x for x in rnd.sample(bank, k + 3) if x != benar][:k - 1]
        kandidat = pengecoh + [benar]
        rnd.shuffle(kandidat)                       # posisi DIACAK -- lihat DISIPLIN
        idx = kandidat.index(benar) + 1
        return ">> %s\n%s\n<< %d\n\n" % (q, "\n".join("- " + c for c in kandidat), idx)

    train, val = [], []
    posisi = [0] * k
    for _ in range(n):
        t = blok(rnd.choice(train_p), bank_train)
        if len(t.encode("utf-8")) <= MAKS_BYTE:
            train.append(t)
            posisi[int(t.rsplit("<< ", 1)[1].strip()) - 1] += 1
    for it in val_p[:1000]:
        t = blok(it, bank_val)
        if len(t.encode("utf-8")) <= MAKS_BYTE:
            val.append(t)

    rnd.shuffle(train)
    rnd.shuffle(val)
    with open(keluar_train, "w", encoding="utf-8") as f:
        f.writelines(train)
    if keluar_val:
        with open(keluar_val, "w", encoding="utf-8") as f:
            f.writelines(val)
    else:
        print("Validasi TIDAK ditulis -- berkas lama dipakai supaya ujiannya sama persis.")

    bt = os.path.getsize(keluar_train)
    bv = os.path.getsize(keluar_val) if keluar_val else 0
    tot = sum(posisi)
    print("Sebaran posisi jawaban benar di data latih: %s"
          % ", ".join("%d=%.1f%%" % (i + 1, 100 * c / tot) for i, c in enumerate(posisi)))
    print("  (harus merata -- kalau timpang, model bisa lulus lewat aturan posisi)")
    print()
    print("Train : %.2f MB, %d contoh -> %s" % (bt / 1048576, len(train), keluar_train))
    if keluar_val:
        print("Val   : %.2f MB, %d contoh -> %s" % (bv / 1048576, len(val), keluar_val))
    print("Token : ~%.2f juta latih   (acak murni = %.0f%%)"
          % (bt / BYTE_PER_TOKEN / 1e6, 100.0 / k))
    print()
    print("Contoh:")
    print("  " + train[0].rstrip().replace("\n", "\n  "))


if __name__ == "__main__":
    main()
