# MENTOKKAN d232, TUAS 2: PRETRAINING LEBIH LAMA (7 Okt 2026).
#
# Konteks: tuas 1 (SFT 2 epoch) SERI di v16 (nyambung 32 vs 29, p = 0,66) -> seri pertama. Val k3 ep4 masih turun
# -0,069/epoch, jadi pretraining belum jenuh. Resep IDENTIK k3_d232 kecuali EPOCH 4 -> 8 (satu cosine utuh 8 epoch,
# mulai dari acak -- BUKAN lanjutan k3_d232, supaya jadwal lr-nya bersih), lalu SFT k3 1 epoch resep identik sft_k3_d232.
# Ukuran: uji bicara v17 (pesan v6 UTAMA) sft_k3e8_d232 lawan sft_k3_d232 (juara; tuas 1 seri, jadi juara tetap).
# Tafsir ditetapkan sebelumnya: menang jelas -> pretraining lebih lama masih tuas; seri -> seri KEDUA = d232 MENTOK.
#
# Ongkos perkiraan: 8 x ~40 menit (220 W) + SFT ~1,5 jam = ~7 jam; di charger kecil ~17 jam.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA. Pretraining lanjut dari state; kalau pretraining sudah selesai
# (log berisi "Selesai"), langsung ke SFT, yang juga lanjut dari state-nya sendiri.

Set-Location "D:\Project Pribadi\AliceBrain"

$selesai = (Test-Path log_k3e8_d232.txt) -and (Select-String -Path log_k3e8_d232.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $selesai) {
    & ".\train_gpu_cepat.exe" `
        1337 `
        checkpoints/k3e8_d232.bin `
        adam_cosine `
        0.01 `
        8 `
        1.0 `
        64 `
        1.0 `
        0 `
        232 `
        928 `
        data/pretrain_dialog_colab3.txt `
        data/pretrain_dialog_val.txt `
        2 `
        1 `
        0.02 `
        0.0024 `
        data/vocab_cerita.bpe `
        2 `
        - `
        16 >> log_k3e8_d232.txt 2>&1
    $selesai = Select-String -Path log_k3e8_d232.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet
}

if ($selesai) {
    & ".\latih_sft_gpu.exe" `
        checkpoints/k3e8_d232.bin `
        checkpoints/sft_k3e8_d232.bin `
        data/sft_k3_train.bin `
        data/sft_k3_val.bin `
        1 `
        0.0003 `
        16 `
        0.01 `
        1337 >> log_sft_k3e8_d232.txt 2>&1
}
