# UJI KEDALAMAN v49 (pra-registrasi HASIL_EKSPERIMEN.md "KANDIDAT SESUDAH v48", 1 Des 2026; dijalankan 6 Des).
# SATU perubahan lawan jalankan_k5_d464.ps1: BENTUK. 4 lapis d356 (4 head, d_head 89, d_ff 1424) = 8.975.640 param
# (+0,56% lawan d464 L2 8.926.080). Sisanya IDENTIK: train_gpu_cepat.exe (init lama), k5, 4 epoch, lr 1,2e-3, batch 16,
# seed 1337, wd 0,01. MAX_ROUND (argv[14]) = 4 DAN KEDALAMAN_AWAL (argv[19]) = 4 -> langsung 4 lapis dlm SATU cosine.
# SFT sama: sft_k5 1 epoch lr 3e-4. Pembanding = sft_k5_d464 yang SUDAH ADA (tak dilatih ulang). lr sengaja tidak disetel.
# PENJAGA epoch 1: skala QK maks < 3 DAN val epoch 1 <= 3,0023 + 0,05 (d464 k5 epoch 1); kalau tidak -> berhenti.
# JEDA: aman kapan pun; jalankan ulang perintah SAMA (resume dari state).

Set-Location "D:\Project Pribadi\AliceBrain"

$selesai = (Test-Path log_k5_L4d356.txt) -and (Select-String -Path log_k5_L4d356.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $selesai) {
    & ".\train_gpu_cepat.exe" `
        1337 `
        checkpoints/k5_L4d356.bin `
        adam_cosine `
        0.01 `
        4 `
        1.0 `
        64 `
        1.0 `
        0 `
        356 `
        1424 `
        data/pretrain_dialog_colab5.txt `
        data/pretrain_dialog_val.txt `
        4 `
        1 `
        0.02 `
        0.0012 `
        data/vocab_cerita.bpe `
        4 `
        - `
        16 >> log_k5_L4d356.txt 2>&1
    $selesai = Select-String -Path log_k5_L4d356.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet
}

if ($selesai) {
    & ".\latih_sft_gpu.exe" `
        checkpoints/k5_L4d356.bin `
        checkpoints/sft_k5_L4d356.bin `
        data/sft_k5_train.bin `
        data/sft_k5_val.bin `
        1 `
        0.0003 `
        16 `
        0.01 `
        1337 >> log_sft_k5_L4d356.txt 2>&1
}
