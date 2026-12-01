# SFT KORPUS TAHAP 3, d=232 (5 Okt 2026) -- resep SFT1 identik (1 epoch, lr 3e-4, batch 16), data k3.
#
# Mulai dari checkpoints/k3_d232.bin. Data: data/sft_k3_train.bin (2.116.045 contoh, 41,0 jt token balasan; giliran i -> i+1 dari 264.355 percakapan p01-p27;
# 7.015 pasangan yang pesannya mirip pesan uji v5/v6 dibuang). Val data/sft_k3_val.bin (pemantau saja).
# Ukuran hasil: UJI BICARA v15 -- UTAMA nyambung calon pertama sft_k3_d232 lawan sft_k2_d232 di PESAN v6.
#
# Ongkos perkiraan: 132.253 langkah; ~90 menit di charger 220 W (P0), ~3,5 jam di charger kecil.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state (tiap 5.000 langkah).

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\latih_sft_gpu.exe" `
    checkpoints/k3_d232.bin `
    checkpoints/sft_k3_d232.bin `
    data/sft_k3_train.bin `
    data/sft_k3_val.bin `
    1 `
    0.0003 `
    16 `
    0.01 `
    1337 >> log_sft_k3_d232.txt 2>&1
