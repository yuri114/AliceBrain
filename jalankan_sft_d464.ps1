# SFT d464 (30 Sep 2026) -- resep SFT1 IDENTIK dengan sft_d232 / sft_d116 pada skala_d464.
#
# Data sft_train.bin (773.817 pasangan Colab), 1 epoch, lr 3e-4, batch 16, wd 0,01, seed 1337.
# Ukuran hasil: UJI BICARA v12 -- nyambung calon pertama sft_d464 lawan sft_d232 (calon v9, identik).
#
# Ongkos perkiraan (charger 220 W, P0): 48.364 langkah x ~107 ms = ~85-90 menit; charger kecil ~2x.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state (tiap 5.000 langkah).

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\latih_sft_gpu.exe" `
    checkpoints/skala_d464.bin `
    checkpoints/sft_d464.bin `
    data/sft_train.bin `
    data/sft_val.bin `
    1 `
    0.0003 `
    16 `
    0.01 `
    1337 >> log_sft_d464.txt 2>&1
