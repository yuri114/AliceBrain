"""Mengambil artikel Wikipedia Indonesia SESUDAH batas 5 MB yang dipakai corpus_id.txt.

Hasilnya ditulis ke data/corpus_id_tambahan.txt, disambung HANYA ke bagian TRAIN oleh
train_gpu (argumen ke-9 `tambahan_mb`). Set validasi & vocab tidak tersentuh, jadi angka
perplexity tetap sebanding dengan seluruh riwayat.

SIFAT PENTING: file ini ditulis BERURUTAN, jadi N MB pertama dari file 35 MB IDENTIK
dengan file 15 MB yang dipakai run-run sebelumnya. Artinya `tambahan_mb=15` tetap
mereproduksi run lama persis, dan `tambahan_mb=35` memakai semuanya. Skrip memverifikasi
sifat ini lewat checksum, bukan mengasumsikannya.

TIDAK memakai streaming. Streaming membaca dataset baris-per-baris lewat banyak permintaan
HTTP kecil, dan tanpa HF_TOKEN itu kena rate-limit berat -- terukur 31 MENIT hanya untuk
5 MB pertama, dan skrip lanjutan harus mengulang bagian itu dari awal. Mengunduh parquet-nya
sekaligus lalu memproses lokal jauh lebih cepat di koneksi Colab. Set HF_TOKEN kalau ada,
itu menaikkan batas laju lagi.

Cara pakai:
    python extract_wikipedia_id_tambahan.py [target_mb] [lewati_mb] [output]

    # korpus tambahan standar (dipakai training):
    python extract_wikipedia_id_tambahan.py 35

    # set uji yang BELUM PERNAH dilatih (lewati 5 MB dasar + 35 MB tambahan):
    python extract_wikipedia_id_tambahan.py 3 41 ../data/uji_holdout.txt
"""
import hashlib
import os
import re
import sys

from datasets import load_dataset

BATAS_DEFAULT = 5 * 1024 * 1024   # HARUS sama dengan TARGET_UKURAN_BYTE di skrip asli
OUTPUT_DEFAULT = "../data/corpus_id_tambahan.txt"

# Ukuran & SHA256 file 15 MB yang dipakai run 188,3 / 173,5 / 144,1 / 141,7.
# Ukurannya BUKAN 15 MB bulat: skrip berhenti SESUDAH melewati ambang, jadi artikel
# terakhir membuatnya sedikit melebihi. Verifikasi harus memakai jumlah byte persis ini.
BYTE_LAMA = 15900892
SHA_LAMA = "d8a5ef0746890d0bb80bddbe599606a8b0f85b05a24b69fe611b39c2ed8c5509"


def bersihkan_teks(teks: str) -> str:
    teks = re.sub(r"\n{3,}", "\n\n", teks)
    teks = re.sub(r"[ \t]+", " ", teks)
    return teks.strip()


def main():
    # Pakai: extract_wikipedia_id_tambahan.py [target_mb] [lewati_mb] [output]
    #
    # `lewati_mb` ada supaya skrip yang sama bisa membuat SET UJI yang belum pernah
    # dilatih: lewati (5 MB korpus dasar + 35 MB korpus tambahan) lalu ambil beberapa
    # MB berikutnya. Itu dipakai mendiagnosis apakah set validasi acuan sudah jenuh --
    # set itu cuma ~33 artikel, dan sesudah korpus dinaikkan 2,19x val nyaris tidak
    # bergerak (144,1 -> 143,3) padahal train membaik 5,7%.
    target_mb = float(sys.argv[1]) if len(sys.argv) >= 2 else 35.0
    lewati_mb = float(sys.argv[2]) if len(sys.argv) >= 3 else 5.0
    output = sys.argv[3] if len(sys.argv) >= 4 else OUTPUT_DEFAULT
    target_byte = int(target_mb * 1024 * 1024)
    batas_lewati = int(lewati_mb * 1024 * 1024)
    print(f"target {target_mb} MB, lewati {lewati_mb} MB, tulis ke {output}")

    print(f"Mengunduh wikimedia/wikipedia 20231101.id (sekali, bukan streaming)...")
    if os.environ.get("HF_TOKEN"):
        print("  HF_TOKEN terpasang -- batas laju lebih tinggi.")
    else:
        print("  HF_TOKEN TIDAK terpasang. Masih jalan, tapi lebih lambat.")
    ds = load_dataset("wikimedia/wikipedia", "20231101.id", split="train")
    print(f"  {len(ds):,} artikel tersedia\n")

    byte_dilewati = 0
    byte_baru = 0
    artikel_dilewati = 0
    artikel_baru = 0

    with open(output, "w", encoding="utf-8") as f:
        for row in ds:
            teks = bersihkan_teks(row["text"])
            if len(teks) < 500:          # lewati stub, sama seperti skrip asli
                continue
            ukuran = len(teks.encode("utf-8")) + 2

            if byte_dilewati < batas_lewati:
                byte_dilewati += ukuran
                artikel_dilewati += 1
                continue
            if byte_baru >= target_byte:
                break

            f.write(teks)
            f.write("\n\n")
            byte_baru += ukuran
            artikel_baru += 1
            if artikel_baru % 2000 == 0:
                print(f"  {artikel_baru} artikel baru, {byte_baru / (1024*1024):.1f} MB...")

    print(f"\nDilewati (sudah ada di corpus_id.txt): {artikel_dilewati} artikel, "
          f"{byte_dilewati / (1024*1024):.2f} MB")
    print(f"Ditulis BARU: {artikel_baru} artikel, {byte_baru / (1024*1024):.2f} MB -> {output}")

    # VERIFIKASI: 15 MB pertama harus identik dengan yang dipakai run-run sebelumnya.
    # Ini yang menjamin `tambahan_mb=15` masih mereproduksi 141,7 dkk.
    if output != OUTPUT_DEFAULT or batas_lewati != BATAS_DEFAULT:
        print("\n(verifikasi prefiks dilewati -- ini bukan korpus tambahan standar)")
        return

    # Ukurannya BUKAN 15 MB bulat: skrip berhenti SESUDAH melewati ambang, jadi artikel
    # terakhir membuatnya sedikit melebihi. Verifikasi memakai jumlah byte persis itu.
    with open(output, "rb") as f:
        awal = f.read(BYTE_LAMA)
    h = hashlib.sha256(awal).hexdigest()
    print(f"\nSHA256 {BYTE_LAMA:,} byte pertama: {h}")
    if len(awal) < BYTE_LAMA:
        print(f"File terlalu pendek ({len(awal):,} byte) -- target_mb kurang dari korpus lama.")
    elif h == SHA_LAMA:
        print("COCOK -- urutan dataset tidak bergeser, angka acuan lama tetap sebanding.")
    else:
        print("TIDAK COCOK dengan korpus yang dipakai run 141,7 dkk.")
        print("Artinya urutan dataset HuggingFace bergeser. Angka baru TIDAK bisa")
        print("dibandingkan langsung dengan riwayat -- putuskan dulu sebelum melatih.")


if __name__ == "__main__":
    main()
