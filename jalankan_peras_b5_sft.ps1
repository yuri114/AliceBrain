# PERAS d464 -- B5 tahap 2: SFT dari k5x_d464 (22 Nov 2026). Gerbang loss B5 LOLOS (-0,0211, KI [-0,0224; -0,0198]).
# Resep IDENTIK sft_k5_d464 (1 epoch, lr 3e-4 cosine+warmup, batch 16, wd 0,01, seed 1337) -- beda hanya titik awal.
# Sesudahnya: python ukur_peras.py b5sft (pendamping) lalu uji bicara v43 (pesan v41, panel v2) lawan sft_k5_d464.
# JEDA: aman kapan pun (state tiap 5.000 langkah); jalankan ulang perintah SAMA.
Set-Location "D:\Project Pribadi\AliceBrain"
& ".\latih_sft_gpu.exe" `
    checkpoints/k5x_d464.bin `
    checkpoints/sft_k5x_d464.bin `
    data/sft_k5_train.bin `
    data/sft_k5_val.bin `
    1 `
    0.0003 `
    16 `
    0.01 `
    1337 >> log_sft_k5x_d464.txt 2>&1
