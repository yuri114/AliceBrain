# SFT KORPUS TAHAP 2, d=232 (2 Okt 2026) -- resep SFT1 identik (1 epoch, lr 3e-4, batch 16), data k2.
#
# Mulai dari checkpoints/k2_d232.bin (jalankan_k2_d232.ps1). Data: data/sft_k2_train.bin = 1.570.983 pasangan
# (giliran i -> i+1 dari 195.814 percakapan p01-p20; 4.958 pasangan yang pesannya mirip pesan v5 dibuang; 30,5 jt
# token balasan, ~2x SFT lama). Val data/sft_k2_val.bin (31.967; sudah dilihat saat pretraining -> pemantau saja).
# Ukuran hasil: UJI BICARA v13 -- nyambung calon pertama sft_k2_d232 lawan sft_d232 (calon v9, identik).
#
# Ongkos perkiraan: 98.187 langkah; ~65-70 menit di charger 220 W (P0), ~2,5 jam di charger kecil.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state (tiap 5.000 langkah).

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\latih_sft_gpu.exe" `
    checkpoints/k2_d232.bin `
    checkpoints/sft_k2_d232.bin `
    data/sft_k2_train.bin `
    data/sft_k2_val.bin `
    1 `
    0.0003 `
    16 `
    0.01 `
    1337 >> log_sft_k2_d232.txt 2>&1
