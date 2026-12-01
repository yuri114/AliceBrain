# SFT d232 (30 Sep 2026) -- fine-tune skala_d232 pada pasangan (pesan -> balasan), loss HANYA di balasan.
#
# Hipotesis: uji bicara v8 menunjukkan ppl 15,0 tak menaikkan nyambung karena objektif pretraining
# (lanjutkan aliran teks terpotong acak) beda bentuk dengan pemakaian (SATU pesan di posisi 0 -> balasan).
# Data: data/sft_train.bin (773.817 pasangan dari 97.940 percakapan Colab; 14,8 jt token balasan),
# val data/sft_val.bin (15.803; percakapan SUDAH dilihat saat pretraining -> hanya pemantau overfit).
# Resep: 1 epoch, lr 3e-4 (1/8 puncak pretraining d232 2,4e-3), batch 16, wd 0,01, cosine+warmup 100.
# Diverifikasi: masker loss (test_sft_masker: linear, bobot-1 = tanpa masker), resume (uji asap identik).
# Ukuran hasil: UJI BICARA v9 (SFT d232 lawan dasar d232 dari v8, pesan v5, kalibrasi nucleus sendiri).
#
# Ongkos perkiraan: 48.364 langkah x ~44 ms (charger 220 W, P0) = ~35-40 menit; charger kecil ~2x.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state (tiap 5.000 langkah).

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\latih_sft_gpu.exe" `
    checkpoints/skala_d232.bin `
    checkpoints/sft_d232.bin `
    data/sft_train.bin `
    data/sft_val.bin `
    1 `
    0.0003 `
    16 `
    0.01 `
    1337 >> log_sft_d232.txt 2>&1
