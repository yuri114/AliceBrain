# MENTOKKAN d232, TUAS 1: SFT 2 EPOCH (6 Okt 2026).
#
# Konteks: user memutuskan mentokkan d232 (3,18 jt) dulu sebelum naik ukuran. Juara sekarang: sft_k3_d232
# (k3_d232 + SFT k3 1 epoch) -- v15: nyambung pesan v6 18%. Tuas termurah yang belum diuji: SFT lebih lama.
# Resep IDENTIK sft_k3_d232 kecuali EPOCH 1 -> 2 (cosine 2 epoch utuh, mulai lagi dari k3_d232 -- bukan lanjutan).
# Ukuran: uji bicara v16 (pesan v6 UTAMA) sft_k3e2_d232 lawan sft_k3_d232. Val SFT dipantau tiap epoch (sudah
# dilihat saat pretraining -> hanya tanda overfit, bukan penentu).
#
# Ongkos perkiraan: 264.506 langkah; ~3 jam di charger 220 W (P0), ~7 jam di charger kecil.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state (tiap 5.000 langkah).

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\latih_sft_gpu.exe" `
    checkpoints/k3_d232.bin `
    checkpoints/sft_k3e2_d232.bin `
    data/sft_k3_train.bin `
    data/sft_k3_val.bin `
    2 `
    0.0003 `
    16 `
    0.01 `
    1337 >> log_sft_k3e2_d232.txt 2>&1
