# KORPUS TAHAP 4 (DATA UNIK), d=232 (13 Okt 2026) -- resep IDENTIK k3_d232 (juara), beda HANYA korpus.
#
# Pertanyaan: koreksi user 8 Okt -- d232 belum mentok; v16/v17 hanya menguji "ulang data yang sama". Tuas sejati = DATA UNIK.
# Korpus: data/pretrain_dialog_colab4.txt (203,5 MB, ~70 jt token = ~22 token/param untuk d232; p01-p36 = 359.651 percakapan
# + dialog lama; tahap 4 = 1.575 topik BARU tanpa tema v6/v7, 90.000 percakapan; percakapan berisi pesan v5/v6/v7 persis
# dibuang). Cek domain (uji_domain_v6.py tahap4): v6 -0,160, v7 -0,191 -- data baru TIDAK lebih dekat ke pesan uji.
# Val TETAP data/pretrain_dialog_val.txt.
# Resep: lr 2,4e-3, 4 epoch, batch 16, wd 0,01, seed 1337, d_model 232, d_ff 928, 2 lapis; lalu SFT k4 1 epoch (lr 3e-4,
# 2.830.009 pasangan, saringan v5/v6/v7 utuh per percakapan).
# Ukuran: uji bicara v19 -- pesan v6 UTAMA (nyambung calon pertama sft_k4_d232 lawan sft_k3_d232) + pesan v7 (kedua),
# satu lembar (calon juara v6 dari v15, v7 dari v18).
#
# Ongkos perkiraan: tokenisasi pertama ~30 menit (cache .tok); ~1,1 jt chunk/epoch -> ~52 menit/epoch di charger 220 W
# (P0); SFT ~177rb langkah ~2 jam -> total ~6 jam. Charger 100 W: ~2-2,5x lebih lama.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA. Pretraining lanjut dari state; kalau sudah selesai (log berisi
# "Selesai"), langsung ke SFT, yang juga lanjut dari state-nya sendiri.

Set-Location "D:\Project Pribadi\AliceBrain"

$selesai = (Test-Path log_k4_d232.txt) -and (Select-String -Path log_k4_d232.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $selesai) {
    & ".\train_gpu_cepat.exe" `
        1337 `
        checkpoints/k4_d232.bin `
        adam_cosine `
        0.01 `
        4 `
        1.0 `
        64 `
        1.0 `
        0 `
        232 `
        928 `
        data/pretrain_dialog_colab4.txt `
        data/pretrain_dialog_val.txt `
        2 `
        1 `
        0.02 `
        0.0024 `
        data/vocab_cerita.bpe `
        2 `
        - `
        16 >> log_k4_d232.txt 2>&1
    $selesai = Select-String -Path log_k4_d232.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet
}

if ($selesai) {
    & ".\latih_sft_gpu.exe" `
        checkpoints/k4_d232.bin `
        checkpoints/sft_k4_d232.bin `
        data/sft_k4_train.bin `
        data/sft_k4_val.bin `
        1 `
        0.0003 `
        16 `
        0.01 `
        1337 >> log_sft_k4_d232.txt 2>&1
}
