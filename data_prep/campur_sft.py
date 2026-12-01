"""Campur data SFT Alice dengan sampel SFT dialog Colab 1:1 (30 Sep 2026).

SFT lanjutan dimulai dari sft_d232 (yang sudah di-SFT pada pasangan dialog Colab). Melatih HANYA pada data
Alice berisiko menggeser model sepenuhnya ke gaya "Alice yang suportif" dan melupakan obrolan umum; sampel
pasangan Colab dengan jumlah SAMA menjaga keduanya. Sampel diambil acak (benih tetap) dari sft_train.tsv.

Keluaran: data/sft_campur_train.tsv. Val tetap data/sft_alice_val.tsv (domain sasaran).
Pakai: python data_prep/campur_sft.py
"""
import io
import os
import random

DATA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))


def main():
    alice = [l for l in io.open(os.path.join(DATA, "sft_alice_train.tsv"), encoding="utf-8") if l.strip()]
    colab = [l for l in io.open(os.path.join(DATA, "sft_train.tsv"), encoding="utf-8") if l.strip()]
    rnd = random.Random(3011)
    sampel = rnd.sample(colab, len(alice))
    campur = alice + sampel
    rnd.shuffle(campur)
    with io.open(os.path.join(DATA, "sft_campur_train.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(campur)
    print("alice %d + colab %d (dari %d) = %d -> data/sft_campur_train.tsv" % (len(alice), len(sampel), len(colab), len(campur)))


if __name__ == "__main__":
    main()
