# PERAS d464 -- B4: SFT LANJUTAN 1 epoch dari sft_k5_d464 (20 Nov 2026, keputusan user: peras d464 sebelum d696).
# Pertanyaan: apakah SFT lebih lama (total 2 lintasan data SFT k5) menolong d464 di dalam domain?
# Resep sama dgn sft_k5_d464 (lr 3e-4 cosine + warmup 100, batch 16, wd 0,01) KECUALI seed 1338 (urutan acak beda dari
# epoch pertama). Gerbang loss (pra-registrasi HASIL "PERAS d464 B4/B5"): python ukur_peras.py b4
# JEDA: aman kapan pun (state tiap 5.000 langkah); jalankan ulang perintah SAMA.
Set-Location "D:\Project Pribadi\AliceBrain"
& ".\latih_sft_gpu.exe" `
    checkpoints/sft_k5_d464.bin `
    checkpoints/sft2_k5_d464.bin `
    data/sft_k5_train.bin `
    data/sft_k5_val.bin `
    1 `
    0.0003 `
    16 `
    0.01 `
    1338 >> log_sft2_k5_d464.txt 2>&1
