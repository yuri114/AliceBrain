"""
Data prep SEKALI JALAN (Python, boleh -- lihat keputusan skope di plan file)
buat nyiapin corpus Bahasa Indonesia asli dari Wikipedia. TIDAK dipanggil
training C++ sama sekali -- cuma nulis satu file teks polos
(data/corpus_id.txt) yang nanti dibaca train.cpp kayak file corpus toy
sebelumnya.

Pakai dataset 'wikimedia/wikipedia' dari HuggingFace (sudah bersih, gak ada
markup wiki/XML yang perlu di-strip manual -- lebih simpel & lebih reliable
daripada nulis parser wiki-markup sendiri kayak yang disebut di plan awal
sebagai opsi wikiextractor/mwparserfromhell).

Cara pakai:
    python extract_wikipedia_id.py
"""

from datasets import load_dataset
import itertools
import re

TARGET_UKURAN_BYTE = 5 * 1024 * 1024  # ~5MB, keputusan user buat percobaan pertama
OUTPUT_PATH = "../data/corpus_id.txt"


def bersihkan_teks(teks: str) -> str:
    # Dataset-nya udah bersih dari markup, tapi tetap rapikan whitespace
    # berlebih (baris kosong berulang, spasi ganda) biar corpus lebih padat.
    teks = re.sub(r"\n{3,}", "\n\n", teks)
    teks = re.sub(r"[ \t]+", " ", teks)
    return teks.strip()


def main():
    print("Streaming dataset wikimedia/wikipedia (20231101.id) dari HuggingFace...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.id", split="train", streaming=True)

    total_byte = 0
    jumlah_artikel = 0
    jumlah_dilewati = 0

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for row in ds:
            if total_byte >= TARGET_UKURAN_BYTE:
                break

            teks = bersihkan_teks(row["text"])
            # Lewati artikel super pendek (stub) -- gak banyak nyumbang buat
            # belajar pola bahasa, cuma nambah noise judul/definisi 1 baris.
            if len(teks) < 500:
                jumlah_dilewati += 1
                continue

            f.write(teks)
            f.write("\n\n")
            total_byte += len(teks.encode("utf-8")) + 2
            jumlah_artikel += 1

            if jumlah_artikel % 200 == 0:
                print(f"  {jumlah_artikel} artikel, {total_byte / (1024*1024):.2f} MB...")

    print(f"\nSelesai: {jumlah_artikel} artikel dipakai ({jumlah_dilewati} stub dilewati)")
    print(f"Ukuran akhir: {total_byte / (1024*1024):.2f} MB -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
