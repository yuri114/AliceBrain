"""Membangun korpus SEDERHANA versi BESAR -- satu-satunya yang berubah: JUMLAH DATA.

KENAPA ADA
----------
`buat_korpus_sederhana.py` menghasilkan 20,64 MB train (6,62 juta token) untuk model
2,88 juta parameter -- cuma 2,3 token per parameter. Chinchilla (Hoffmann dkk. 2022)
menaruh titik impas efisiensi di ~20 token/parameter, dan model produksi sengaja jauh
melewatinya (Llama 3 8B ~1.875 token/parameter) karena training itu biaya SEKALI
sedangkan inference biaya SELAMANYA -- model kecil yang dilatih lama menang telak untuk
perangkat terbatas. Persis bentuk yang dibutuhkan Alice.

Model 2,88 juta parameter berarti:
    20 token/param  ->  57,6 juta token  ->  ~188 MB
    52 token/param  -> ~150 juta token   -> ~500 MB  (perkiraan langit-langit sumber)

Script ini TIDAK mengubah satu pun aturan pembersihan. Ia MENGIMPOR `bersihkan()` dan
`layak()` LANGSUNG dari `buat_korpus_sederhana.py` -- bukan menyalinnya -- supaya secara
konstruksi mustahil menyimpang. Yang berbeda cuma: ia membaca sumber yang sama LEBIH JAUH.

DISIPLIN PERBANDINGAN (pelajaran dari kekeliruan sub20 vs sub20_L4)
-------------------------------------------------------------------
Waktu itu kebersihan korpus DAN kedalaman model diubah bersamaan, sehingga selisih 2,2%
tidak bisa dinisbatkan ke salah satunya. Di sini kesalahan yang sama dihindari lewat tiga
aturan keras:

1. `val_sederhana.txt` TIDAK ditulis ulang sama sekali. Validasi lama dipakai apa adanya,
   supaya perplexity baru langsung sebanding dengan 34,1 milik `sub_d256_L2`.
2. Blok validasi tetap DILEWATI dengan ambang byte yang sama persis, jadi train baru tetap
   tidak beririsan dengan validasi (film-filmnya berbeda, seperti sebelumnya).
3. `train_besar.txt` WAJIB BERAWALAN BYTE-IDENTIK dengan `train_sederhana.txt`. Ini
   diverifikasi otomatis di akhir dan script GAGAL KERAS kalau meleset -- karena awalan
   yang berbeda berarti ada aturan yang tanpa sengaja bergeser, dan seluruh perbandingan
   jadi tidak sah tanpa kita sadari.

CARA PAKAI
----------
    python buat_korpus_besar.py [target_mb]      default 0 = sebanyak-banyaknya
"""
import gzip
import os
import sys

import buat_korpus_sederhana as dasar   # sumber tunggal aturan pembersihan

TARGET_VAL = int(1.0 * 1024 * 1024)     # ambang yang sama persis dengan script lama
P_TRAIN_LAMA = dasar.DIR_DATA + "/train_sederhana.txt"
P_VAL_LAMA = dasar.DIR_DATA + "/val_sederhana.txt"
P_TRAIN_BARU = dasar.DIR_DATA + "/train_besar.txt"

BYTE_PER_TOKEN = 21639503 / 6616716     # terukur dari korpus lama: 3,27 byte/token
PARAM_MODEL = 2878016                   # d_model=256, n_layer=1 (kedalaman 1)


def verifikasi_awalan(p_baru: str, p_lama: str) -> None:
    """Pastikan file baru diawali isi file lama, byte demi byte."""
    n = os.path.getsize(p_lama)
    with open(p_baru, "rb") as fb, open(p_lama, "rb") as fl:
        sisa = n
        while sisa > 0:
            blok = min(1 << 20, sisa)
            if fb.read(blok) != fl.read(blok):
                raise SystemExit(
                    "GAGAL: %s tidak berawalan identik dengan %s.\n"
                    "Aturan pembersihan bergeser -- perbandingan ke 34,1 TIDAK sah."
                    % (p_baru, p_lama))
            sisa -= blok
    print("  awalan %d byte cocok byte-demi-byte dengan korpus lama -- OK" % n)


def main():
    target_mb = float(sys.argv[1]) if len(sys.argv) >= 2 else 0.0
    target_train = int(target_mb * 1024 * 1024) if target_mb > 0 else None

    if not os.path.exists(dasar.SUMBER):
        raise SystemExit("sumber tidak ada: %s" % dasar.SUMBER)
    for p in (P_TRAIN_LAMA, P_VAL_LAMA):
        if not os.path.exists(p):
            raise SystemExit("korpus lama tidak ada: %s -- dibutuhkan untuk verifikasi." % p)

    print("target train : %s" % ("%.0f MB" % target_mb if target_train else "sebanyak-banyaknya"))
    print("validasi     : %s TIDAK DISENTUH (dipakai apa adanya)" % P_VAL_LAMA)
    print("blok         : %d baris berurutan, dipisah baris kosong\n" % dasar.BARIS_PER_BLOK)

    ft = open(P_TRAIN_BARU, "w", encoding="utf-8")
    byte_v = byte_t = 0
    n_blok_v = n_blok_t = 0
    dibuang = dipakai = 0
    blok = []

    with gzip.open(dasar.SUMBER, "rt", encoding="utf-8", errors="replace") as f:
        for baris in f:
            b = dasar.bersihkan(baris)
            if not dasar.layak(b):
                dibuang += 1
                continue
            dipakai += 1
            blok.append(b)
            if len(blok) < dasar.BARIS_PER_BLOK:
                continue
            teks = "\n".join(blok) + "\n\n"
            blok = []
            n = len(teks.encode("utf-8"))
            if byte_v < TARGET_VAL:
                byte_v += n            # wilayah validasi -- DILEWATI, tidak ditulis
                n_blok_v += 1
                continue
            ft.write(teks)
            byte_t += n
            n_blok_t += 1
            if n_blok_t % 100000 == 0:
                print("  train %.1f MB..." % (byte_t / 1048576), flush=True)
            if target_train and byte_t >= target_train:
                break
    ft.close()

    tok = byte_t / BYTE_PER_TOKEN
    print()
    print("Dilewati (wilayah validasi): %6.2f MB, %6d blok" % (byte_v / 1048576, n_blok_v))
    print("Train                      : %6.2f MB, %6d blok -> %s"
          % (byte_t / 1048576, n_blok_t, P_TRAIN_BARU))
    print("Baris                      : %d dipakai, %d dibuang (%.1f%% tersaring)"
          % (dipakai, dibuang, 100 * dibuang / max(1, dipakai + dibuang)))
    print()
    print("Perkiraan token   : %.1f juta (pada %.2f byte/token, terukur dari korpus lama)"
          % (tok / 1e6, BYTE_PER_TOKEN))
    print("Token / parameter : %.1f  (model %d parameter, Chinchilla ~20)"
          % (tok / PARAM_MODEL, PARAM_MODEL))
    print("Dibanding korpus lama: %.1fx lipat" % (byte_t / os.path.getsize(P_TRAIN_LAMA)))
    print()
    print("Verifikasi awalan identik:")
    verifikasi_awalan(P_TRAIN_BARU, P_TRAIN_LAMA)


if __name__ == "__main__":
    main()
