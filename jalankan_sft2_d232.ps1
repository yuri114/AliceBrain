# SFT TAHAP 2 (30 Sep 2026) -- sft_d232 dilanjutkan pada campuran data Alice + dialog Colab (1:1).
#
# Hipotesis: sisa kesalahan v9 menumpuk di jenis pesan yang jarang ada di dialog dua teman (sapaan/pamit,
# minta saran/doa, kabar buruk dibalas "seru"). Data Alice (Colab, Sahabat-AI, 12 kategori) mengisinya.
# Cek buta 100 pasangan acak: nyambung 99% / wajar 95%.
# Data: data/sft_campur_train.bin = 89.287 pasangan Alice (sesudah penjaga v5 membuang 5.101 yang mirip pesan uji)
#       + 89.287 sampel acak pasangan Colab -> 176.614 contoh (1.960 > 65 token dilewati), 3,58 jt token balasan.
# Val : data/sft_alice_val.bin (1.812, domain sasaran, dibagi per panggilan -> tak pernah dilihat).
# Resep: mulai dari checkpoints/sft_d232.bin, 2 epoch, lr 3e-4, batch 16, wd 0,01, cosine+warmup 100.
# Ukuran hasil: UJI BICARA v10 (pesan v5; SFT2 lawan SFT1, kalibrasi nucleus sendiri). Val loss hanya pemantau.
#
# Ongkos perkiraan: 2 x 11.038 langkah; ~8 menit/epoch di charger 220 W (P0), ~17 menit di charger kecil.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state.

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\latih_sft_gpu.exe" `
    checkpoints/sft_d232.bin `
    checkpoints/sft2_d232.bin `
    data/sft_campur_train.bin `
    data/sft_alice_val.bin `
    2 `
    0.0003 `
    16 `
    0.01 `
    1337 >> log_sft2_d232.txt 2>&1
