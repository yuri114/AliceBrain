# KORPUS TAHAP 2, d=232 (2 Okt 2026) -- uji KEKURANGAN DATA: resep IDENTIK skala_d232, beda HANYA korpus.
#
# Konteks: v12 -- d464 (8,9 jt) = d232 (3,2 jt) di korpus 23 jt token; pretraining d464 jenuh-data. User: tambah data
# dan latih d232 SAMPAI MENTOK dulu, baru naik ke d464.
# Korpus: data/pretrain_dialog_colab2.txt (122,8 MB, ~41 jt token = 1,8x; p01-p20 Colab, 199.807 percakapan + dialog
# lama; tahap 2 = 154 topik BARU + 40 situasi, cek buta 60 pasangan ~95/95; percakapan berisi pesan v5 persis dibuang).
# Val TETAP data/pretrain_dialog_val.txt (sebanding langsung dgn skala_d232: 3,0382/2,8790/2,7696/2,7081).
# Resep skala_d232: lr 2,4e-3, 4 epoch, batch 16, wd 0,01, seed 1337, d_model 232, d_ff 928, 2 lapis.
# d232 di korpus ini: ~12,9 token/param unik (dulu 7,3).
# Sesudahnya: jalankan_sft_k2_d232.ps1 -> uji bicara v13 lawan sft_d232.
#
# Ongkos perkiraan: tokenisasi pertama ~20 menit (cache .tok ditulis); ~640rb chunk/epoch x 2,76 ms = ~30 menit/epoch
# di charger 220 W (P0) -> ~2-2,5 jam total; charger kecil ~2,5x.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state.

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\train_gpu_cepat.exe" `
    1337 `
    checkpoints/k2_d232.bin `
    adam_cosine `
    0.01 `
    4 `
    1.0 `
    64 `
    1.0 `
    0 `
    232 `
    928 `
    data/pretrain_dialog_colab2.txt `
    data/pretrain_dialog_val.txt `
    2 `
    1 `
    0.02 `
    0.0024 `
    data/vocab_cerita.bpe `
    2 `
    - `
    16 >> log_k2_d232.txt 2>&1
