"""Membangun split train/validasi yang BENAR: validasi acak, DI LUAR wilayah terlatih.

KENAPA INI ADA
--------------
Set validasi lama adalah 10% TERAKHIR dari data/corpus_id.txt -- sekitar 33 artikel
Wikipedia (117.141 token), diambil dari 332 artikel PERTAMA dump. Seluruh riwayat
497,2 -> 143,3 diukur di sampel sesempit itu, dan diagnostik 24 Agu membuktikan sampel
itu sudah JENUH: dua model yang di sana tidak bisa dibedakan (144,1 vs 143,3) berbeda
3,86x di teks lain.

VERSI PERTAMA SKRIP INI SALAH -- CATATAN PENTING
-----------------------------------------------
Versi pertama mengambil validasi acak dari SELURUH dump lalu mengecualikannya dari
train_acak.txt. Itu bocor parah, dan hasilnya sempat dikira temuan besar:

    model_data40 (korpus 40 MB)  143,3 -> 79,9   MEMBAIK di set yang lebih sulit
    model_d160   (korpus 20 MB)  141,7 -> 369,7  memburuk
    model_a10e16 (korpus  5 MB)  173,5 -> 466,9  memburuk

Sebuah model tidak bisa jadi lebih baik saat soalnya dipersulit. Penyebabnya: yang
dikecualikan hanya train_acak.txt -- korpus BARU -- padahal semua checkpoint yang
dievaluasi dilatih dengan korpus LAMA, yaitu prefiks berurutan dari dump. Validasi acak
dari seluruh dump otomatis jatuh di dalam prefiks itu. Urutan yang keluar bukan urutan
kualitas, melainkan urutan seberapa banyak set validasi sudah DIHAFAL: makin besar
korpus, makin banyak bocor, makin bagus skornya.

ATURANNYA: set validasi harus bersih terhadap SETIAP model yang dibandingkan, bukan
hanya terhadap model yang akan dilatih berikutnya.

CARA VERSI INI MEMPERBAIKINYA
-----------------------------
Semua korpus lama adalah prefiks berurutan dari dump yang sama, jadi ada satu batas:
`kecualikan_mb` (default 40 MB = korpus terbesar yang pernah dipakai). Artikel validasi
diambil ACAK dari wilayah SESUDAH batas itu -- wilayah yang belum pernah dilihat
checkpoint mana pun. Train tetap diambil dari prefiks, jadi keduanya tidak beririsan.

Sisa bias yang JUJUR disebut: model berkorpus besar berhenti lebih dekat ke batas, jadi
masih sedikit lebih "dekat" ke wilayah validasi. Tapi validasi diambil acak dari ratusan
ribu artikel di ekor dump, bukan dari artikel yang persis bertetangga dengan batas, jadi
efeknya kecil -- beda jauh dengan mengiris tepat sesudah korpus.

Skrip ini TIDAK percaya pada penalaran indeks di atas: ia MEMVERIFIKASI hasilnya dengan
mencocokkan tiap artikel validasi ke isi korpus lama secara harfiah, dan gagal keras
kalau masih ada yang bocor.

ONGKOSNYA: angka baru TIDAK sebanding dengan riwayat 497,2 -> 143,3. Itu disengaja --
angka yang sebanding tapi tidak bermakna lebih buruk daripada angka baru yang jujur.

Cara pakai:
    python buat_split_acak.py [train_mb] [n_val] [seed] [kecualikan_mb] [sufiks]
    # default: 40 MB train, 500 artikel validasi, seed 42, batas bersih 40 MB
    # sufiks menamai output: "80" -> data/train_bersih80.txt & data/val_bersih80.txt
"""
import hashlib
import os
import random
import re
import sys

from datasets import load_dataset

DIR_DATA = "../data"
# Diisi di main() -- sufiks membedakan split dengan BATAS BERSIH berbeda, supaya
# split batas-40MB tidak tertimpa saat membuat yang batas-80MB.
PATH_TRAIN = None
PATH_VAL = None
MIN_PANJANG = 500          # lewati stub, sama seperti skrip korpus lama

# Korpus lama, dipakai HANYA untuk memverifikasi bahwa validasi benar-benar bersih.
KORPUS_LAMA = [DIR_DATA + "/corpus_id.txt", DIR_DATA + "/corpus_id_tambahan.txt"]
PANJANG_SIDIK = 400        # potongan awal artikel yang dicari harfiah di korpus lama


def bersihkan_teks(teks: str) -> str:
    teks = re.sub(r"\n{3,}", "\n\n", teks)
    teks = re.sub(r"[ \t]+", " ", teks)
    return teks.strip()


def cari_batas_bersih(ds, total, batas_byte):
    """Indeks artikel pertama yang BELUM tercakup korpus lama sebesar batas_byte."""
    byte = 0
    for i in range(total):
        if byte >= batas_byte:
            return i
        teks = bersihkan_teks(ds[i]["text"])
        if len(teks) < MIN_PANJANG:
            continue
        byte += len(teks.encode("utf-8")) + 2
    raise SystemExit("dump lebih kecil dari batas kecualikan -- turunkan kecualikan_mb")


def verifikasi_bersih(artikel_val):
    """Gagal keras kalau ada artikel validasi yang muncul harfiah di korpus lama."""
    ada = [p for p in KORPUS_LAMA if os.path.exists(p)]
    if not ada:
        print("\n[verifikasi dilewati] korpus lama tidak ada di sini -- jalankan di mesin")
        print("                       yang punya data/corpus_id*.txt untuk bukti penuh.")
        return
    lama = ""
    for p in ada:
        with open(p, encoding="utf-8") as f:
            lama += f.read()
    print(f"\nVerifikasi kebocoran terhadap {len(ada)} korpus lama ({len(lama)/1024/1024:.1f} MB):")
    bocor = [t[:60] for t in artikel_val if t[:PANJANG_SIDIK] in lama]
    if bocor:
        print(f"  GAGAL: {len(bocor)} dari {len(artikel_val)} artikel validasi ADA di korpus lama.")
        for b in bocor[:5]:
            print("    - " + repr(b))
        raise SystemExit("split ditolak -- masih bocor, jangan dipakai mengevaluasi apa pun")
    print(f"  OK: 0 dari {len(artikel_val)} artikel validasi muncul di korpus lama.")


def main():
    train_mb = float(sys.argv[1]) if len(sys.argv) >= 2 else 40.0
    n_val = int(sys.argv[2]) if len(sys.argv) >= 3 else 500
    seed = int(sys.argv[3]) if len(sys.argv) >= 4 else 42
    kecualikan_mb = float(sys.argv[4]) if len(sys.argv) >= 5 else 40.0
    sufiks = sys.argv[5] if len(sys.argv) >= 6 else ""
    global PATH_TRAIN, PATH_VAL
    PATH_TRAIN = DIR_DATA + "/train_bersih%s.txt" % sufiks
    PATH_VAL = DIR_DATA + "/val_bersih%s.txt" % sufiks
    target_train = int(train_mb * 1024 * 1024)

    if train_mb > kecualikan_mb:
        raise SystemExit(f"train_mb ({train_mb}) > kecualikan_mb ({kecualikan_mb}): "
                         "train akan menabrak wilayah validasi. Naikkan kecualikan_mb.")

    print(f"train {train_mb} MB, validasi {n_val} artikel acak, seed {seed}")
    print(f"validasi diambil SESUDAH {kecualikan_mb} MB pertama (wilayah terlatih)\n")
    if not os.environ.get("HF_TOKEN"):
        print("HF_TOKEN tidak terpasang -- unduhan lebih lambat tapi tetap jalan.\n")
    ds = load_dataset("wikimedia/wikipedia", "20231101.id", split="train")
    total = len(ds)
    print(f"{total:,} artikel di dump")

    batas = cari_batas_bersih(ds, total, int(kecualikan_mb * 1024 * 1024))
    print(f"batas bersih: artikel #{batas:,} ({total - batas:,} artikel tersedia untuk validasi)\n")

    # --- pilih indeks validasi ACAK dari wilayah BERSIH saja ---
    rng = random.Random(seed)
    kandidat = rng.sample(range(batas, total), min(n_val * 3, total - batas))

    byte_val = 0
    dipakai_val = []
    teks_val = []
    with open(PATH_VAL, "w", encoding="utf-8") as f:
        for i in sorted(kandidat):
            if len(dipakai_val) >= n_val:
                break
            teks = bersihkan_teks(ds[i]["text"])
            if len(teks) < MIN_PANJANG:
                continue
            f.write(teks)
            f.write("\n\n")
            byte_val += len(teks.encode("utf-8")) + 2
            dipakai_val.append(i)
            teks_val.append(teks)
    print(f"Validasi : {len(dipakai_val)} artikel, {byte_val/1024/1024:.2f} MB -> {PATH_VAL}")

    # --- tulis train dari prefiks (selalu di bawah batas, jadi tak mungkin beririsan) ---
    byte_train = 0
    n_train = 0
    with open(PATH_TRAIN, "w", encoding="utf-8") as f:
        for i in range(batas):
            if byte_train >= target_train:
                break
            teks = bersihkan_teks(ds[i]["text"])
            if len(teks) < MIN_PANJANG:
                continue
            f.write(teks)
            f.write("\n\n")
            byte_train += len(teks.encode("utf-8")) + 2
            n_train += 1
            if n_train % 5000 == 0:
                print(f"  train {n_train} artikel, {byte_train/1024/1024:.1f} MB...")
    print(f"Train    : {n_train} artikel, {byte_train/1024/1024:.2f} MB -> {PATH_TRAIN}")
    print(f"           (indeks train < {batas:,} <= indeks validasi -- tidak mungkin beririsan)")

    verifikasi_bersih(teks_val)

    print("\nSHA256 (catat ini; dipakai memverifikasi split di sesi lain):")
    for p in (PATH_TRAIN, PATH_VAL):
        with open(p, "rb") as f:
            print(f"  {hashlib.sha256(f.read()).hexdigest()}  {os.path.basename(p)}")


if __name__ == "__main__":
    main()
