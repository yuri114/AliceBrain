# KAPASITAS DI KORPUS LUAS: d=116 di korpus k3 (8 Okt 2026, usul user sambil menunggu produksi tahap 4).
#
# Konteks: v11 (korpus lama ~23 jt token) -- sft_d232 43% lawan sft_d116 23% nyambung (p = 0,0008): kapasitas menolong
# di bawah SFT. Sejak itu korpus naik ke k3 (54,69 jt token, cakupan luas). Di k3: d232 (3,18 jt) = 17,2 token/param,
# d116 (1,28 jt) = ~43 token/param. Pertanyaan: di data yang lebih besar & luas, berapa jarak d116 ke d232 sekarang?
# Resep IDENTIK skala_d116 (lr 4,8e-3, d_ff 464, 4 epoch, batch 16, seed 1337) kecuali korpus = k3; SFT k3 1 epoch resep
# identik sft_k3_d232 (lr 3e-4) -- keterbatasan sama dgn v11: lr SFT sama utk kedua ukuran.
# Ukuran: uji bicara v18, pesan v6 UTAMA (nyambung calon pertama sft_k3_d116 lawan sft_k3_d232) + pesan v7 (kedua).
#
# Ongkos perkiraan (charger 220 W, P0): ~20 menit/epoch x 4 + SFT ~45 menit = ~2-2,5 jam; charger kecil ~2-2,5x.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA. Pretraining lanjut dari state; kalau sudah selesai (log berisi
# "Selesai"), langsung ke SFT, yang juga lanjut dari state-nya sendiri.

Set-Location "D:\Project Pribadi\AliceBrain"

$selesai = (Test-Path log_k3_d116.txt) -and (Select-String -Path log_k3_d116.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $selesai) {
    & ".\train_gpu_cepat.exe" `
        1337 `
        checkpoints/k3_d116.bin `
        adam_cosine `
        0.01 `
        4 `
        1.0 `
        64 `
        1.0 `
        0 `
        116 `
        464 `
        data/pretrain_dialog_colab3.txt `
        data/pretrain_dialog_val.txt `
        2 `
        1 `
        0.02 `
        0.0048 `
        data/vocab_cerita.bpe `
        2 `
        - `
        16 >> log_k3_d116.txt 2>&1
    $selesai = Select-String -Path log_k3_d116.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet
}

if ($selesai) {
    & ".\latih_sft_gpu.exe" `
        checkpoints/k3_d116.bin `
        checkpoints/sft_k3_d116.bin `
        data/sft_k3_train.bin `
        data/sft_k3_val.bin `
        1 `
        0.0003 `
        16 `
        0.01 `
        1337 >> log_sft_k3_d116.txt 2>&1
}
