# KAPASITAS d696 di korpus k5 (20 Nov 2026). Keputusan user (20 Nov): naikkan model, sesudah v39 (kapasitas d464 > d232
# DI DALAM DOMAIN, panel 24:9 p = 0,014) dan semua jalur data-generator tertutup (v19/v25/v38 seri, pilot ragam nol lolos,
# lebar bahasa tak didukung).
#
# Resep IDENTIK k5_d464 / sft_k5_d464 -- yang berubah hanya UKURAN: d_model 696 (d464 x 1,5), d_ff 2784 (4x), lr 8e-4
# (aturan lr ~ 1/d_model yang sama dgn d232 2,4e-3 -> d464 1,2e-3), 2 lapis, 4 epoch, batch 16, wd 0,01, seed 1337, init
# bawaan; lalu SFT k5 1 epoch (lr 3e-4). Parameter 17.260.448 (d464: 8.926.080, 1,93x); 113,4 jt token = 6,6 token/param.
# Uji asap 20 Nov (berkas kecil): d696 1,81x lebih lambat dari d464, VRAM aman, SFT jalan.
#
# Ongkos perkiraan (charger 220 W; k5_d464 nyata: ~1 jam/epoch, SFT 17,9 jam): pretraining ~7,5 jam, SFT ~32 jam -> ~40 jam.
# JEDA: aman kapan pun (bobot ikut di state); jalankan ulang perintah SAMA. Kalau GPU melambat: cek batas 30 W (restart).

Set-Location "D:\Project Pribadi\AliceBrain"

$selesai = (Test-Path log_k5_d696.txt) -and (Select-String -Path log_k5_d696.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $selesai) {
    & ".\train_gpu_cepat.exe" `
        1337 `
        checkpoints/k5_d696.bin `
        adam_cosine `
        0.01 `
        4 `
        1.0 `
        64 `
        1.0 `
        0 `
        696 `
        2784 `
        data/pretrain_dialog_colab5.txt `
        data/pretrain_dialog_val.txt `
        2 `
        1 `
        0.02 `
        0.0008 `
        data/vocab_cerita.bpe `
        2 `
        - `
        16 >> log_k5_d696.txt 2>&1
    $selesai = Select-String -Path log_k5_d696.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet
}

if ($selesai) {
    & ".\latih_sft_gpu.exe" `
        checkpoints/k5_d696.bin `
        checkpoints/sft_k5_d696.bin `
        data/sft_k5_train.bin `
        data/sft_k5_val.bin `
        1 `
        0.0003 `
        16 `
        0.01 `
        1337 >> log_sft_k5_d696.txt 2>&1
}
