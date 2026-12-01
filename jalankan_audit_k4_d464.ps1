# d464 di korpus k4 dengan UTANG PIPA DIBAYAR (3 Nov 2026, audit cara melatih bagian c). Resep k4_d464 IDENTIK (d_model 464,
# d_ff 1856, 2 lapis, seq 64, 4 epoch, lr 1,2e-3, wd 0,01, batch 16, seed 1337, korpus pretrain_dialog_colab4) KECUALI:
#   1. init_fanin   : bobot matriks uniform +/- 1/sqrt(fan_in), bukan +/-0,1 tetap (2,15x terlalu besar di d464)
#   2. offset_acak  : batas chunk 64 token digeser acak tiap epoch (dulu konteks identik di 4 epoch)
#   3. val BERSIH   : pretraining -> data/pretrain_val_colab_heldout.txt (2.500 percakapan p37-p60, distribusi Colab,
#                     tak pernah dilatih; dulu XPersona); SFT -> data/audit_heldout/baru.bin (dulu val yang sudah dilihat)
#   Clip TETAP 200: diukur 3 Nov (d232 batch 16) p50 ~43-50, p99 ~54-66, memangkas 0,2% lonjakan -- bekerja semestinya.
#   Trainer: train_gpu_audit.exe (train_gpu.cu + flag init_fanin/clip + pencatat norma; tanpa flag = exe lama dalam derau:
#   val 3,0855/3,0896 lawan 3,0913/3,0929). SFT: latih_sft_gpu.exe produksi, resep sft_k4_d464 identik.
#
# Uji asap (12 MB, d232, 1 epoch): init_fanin + offset_acak val 3,0056 lawan 3,0855 (-0,08).
#
# DITETAPKAN SEBELUM TRAINING -- UTAMA: ukur_heldout.py loss `baru` sft_audit_k4_d464 lawan sft_k4_d464 (uji berpasangan,
# set held-out bersih p37-p60). Kedua: selisih/%pakai; jurang hafalan; lalu uji bicara (calon pertama & MMI) di v6+v7+v8
# DIGABUNG (300 pesan; satu set 100 pesan hanya peka selisih >= ~15 poin).
# CATATAN: lr 1,2e-3 disetel (skala_lr464) untuk init LAMA -- init baru bisa punya lr optimum lain (confound diakui).
# Ongkos perkiraan di P0: pretraining ~4 x 6.200 dtk = ~7 jam, SFT ~5 jam. Bila GPU terkunci 30 W: ~2,4x lebih lama.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state.

Set-Location "D:\Project Pribadi\AliceBrain"
$selesai = (Test-Path log_audit_k4_d464.txt) -and (Select-String -Path log_audit_k4_d464.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $selesai) {
    & ".\train_gpu_audit.exe" `
        1337 `
        checkpoints/audit_k4_d464.bin `
        adam_cosine `
        0.01 `
        4 `
        1.0 `
        64 `
        1.0 `
        0 `
        464 `
        1856 `
        data/pretrain_dialog_colab4.txt `
        data/pretrain_val_colab_heldout.txt `
        2 `
        1 `
        0.02 `
        0.0012 `
        data/vocab_cerita.bpe `
        2 `
        offset_acak `
        16 `
        init_fanin >> log_audit_k4_d464.txt 2>&1
    $selesai = Select-String -Path log_audit_k4_d464.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet
}
if ($selesai) {
    & ".\latih_sft_gpu.exe" `
        checkpoints/audit_k4_d464.bin `
        checkpoints/sft_audit_k4_d464.bin `
        data/sft_k4_train.bin `
        data/audit_heldout/baru.bin `
        1 `
        0.0003 `
        16 `
        0.01 `
        1337 >> log_sft_audit_k4_d464.txt 2>&1
}
