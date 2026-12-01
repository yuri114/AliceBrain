# KAPASITAS: d=464 (8,93 jt) di korpus k4 (13 Okt 2026). Keputusan user: peras d232 sampai semua opsi tertutup, baru
# tambah kapasitas. Tertutup: epoch tambahan (v16/v17), data unik k4 (v19), d116 (v18), model terbalik (v21), kolam 32 (v22).
#
# v12 dulu: d464 = d232 di korpus lama (~23 jt token, ~2,6 token/param per epoch) -> diduga kekurangan data. Sekarang korpus
# k4 ~70 jt token = ~7,8 token/param per epoch (4 epoch ~31 lintasan/param). Resep: d_model 464, d_ff 1856, 2 lapis,
# lr 1,2e-3 (tuning d464 30 Sep: val terendah), 4 epoch, batch 16, wd 0,01, seed 1337 -- lain-lain identik k4_d232.
# Lalu SFT k4 1 epoch (lr 3e-4, resep identik).
# Ukuran: uji bicara v23 -- sft_k4_d464 lawan juara sft_k3_d232, KEDUANYA dinilai calon pertama (A) DAN MMI (M), pesan v6
# (UTAMA: nyambung M d464 lawan M juara) + v7.
#
# Ongkos perkiraan (charger 220 W, P0): ~6,8 ms/chunk x ~1,1 jt chunk = ~2 jam/epoch x 4 = ~8 jam, + SFT ~5 jam = ~13 jam.
# Charger 100 W: ~2-2,5x lebih lama. JEDA: aman kapan pun (bobot ikut di state); jalankan ulang perintah yang SAMA.

Set-Location "D:\Project Pribadi\AliceBrain"

$selesai = (Test-Path log_k4_d464.txt) -and (Select-String -Path log_k4_d464.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $selesai) {
    & ".\train_gpu_cepat.exe" `
        1337 `
        checkpoints/k4_d464.bin `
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
        data/pretrain_dialog_val.txt `
        2 `
        1 `
        0.02 `
        0.0012 `
        data/vocab_cerita.bpe `
        2 `
        - `
        16 >> log_k4_d464.txt 2>&1
    $selesai = Select-String -Path log_k4_d464.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet
}

if ($selesai) {
    & ".\latih_sft_gpu.exe" `
        checkpoints/k4_d464.bin `
        checkpoints/sft_k4_d464.bin `
        data/sft_k4_train.bin `
        data/sft_k4_val.bin `
        1 `
        0.0003 `
        16 `
        0.01 `
        1337 >> log_sft_k4_d464.txt 2>&1
}
