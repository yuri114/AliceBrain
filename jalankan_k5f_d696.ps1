# d696 ULANG dengan INIT FAN-IN (1 Des 2026). Run k5_d696 lama DIHENTIKAN: attention JENUH (gradien W_q/W_k ~0, skala
# skor QK 6-51 lawan 0,2-1,1 di d232/d464; audit gradien GPU = CPU -> bukan bug kernel), val epoch 1 3,2706 > d232.
# Probe 40rb chunk (probe_d696.py): init_fanin d696 loss 3,555 lawan resep lama 3,824 dan d464 lama 3,709.
#
# Resep = jalankan_k5_d696.ps1, SATU perubahan: train_gpu_audit.exe + flag init_fanin (audit 3 Nov; di d464 init ini
# mempercepat awal lalu SERI di akhir). Val, offset tetap, lr 8e-4, 4 epoch, batch 16, seed 1337 tak berubah.
# Checkpoint BARU (k5f_d696 / sft_k5f_d696) -- run lama k5_d696 dibiarkan utuh sebagai bukti.
# PENJAGA: sesudah epoch 1, val harus < 3,0023 (d464 k5 epoch 1) DAN skala skor QK maks < 3; kalau tidak -> berhenti.
# JEDA: aman kapan pun; jalankan ulang perintah SAMA (resume dari state).

Set-Location "D:\Project Pribadi\AliceBrain"

$selesai = (Test-Path log_k5f_d696.txt) -and (Select-String -Path log_k5f_d696.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $selesai) {
    & ".\train_gpu_audit.exe" `
        1337 `
        checkpoints/k5f_d696.bin `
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
        16 `
        init_fanin >> log_k5f_d696.txt 2>&1
    $selesai = Select-String -Path log_k5f_d696.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet
}

if ($selesai) {
    & ".\latih_sft_gpu.exe" `
        checkpoints/k5f_d696.bin `
        checkpoints/sft_k5f_d696.bin `
        data/sft_k5_train.bin `
        data/sft_k5_val.bin `
        1 `
        0.0003 `
        16 `
        0.01 `
        1337 >> log_sft_k5f_d696.txt 2>&1
}
