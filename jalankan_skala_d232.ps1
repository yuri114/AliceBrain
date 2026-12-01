# SKALA, RUN 2/2: d=232 (29 Sep 2026) -- efek KAPASITAS bersih lawan skala_d116 (pipa identik).
#
# d_model 232, d_ff 928, 2 lapis (kedalaman 2 = tuas terbaik; 2->4 nol, lihat memori kedalaman bersih).
# ~3,2 jt parameter (d116: 1,27 jt); 23,16 jt token/epoch = ~7 token/param per epoch, ~29 sepanjang
# 4 epoch. lr DIISI dari jalankan_skala_lr232.ps1 (aturan: val terendah).
# Hasil utama BUKAN val ppl (ppl bukan proxy mutu bicara -- v6) melainkan UJI BICARA gaya v7
# (pesan v5, kalibrasi nucleus per generator via pilih_dekode2.py, nilai buta satu lembar).
#
# Ongkos perkiraan (charger 220 W, P0): 2,76 ms/chunk -> ~18 menit/epoch x 4 = ~1,2 jam (charger kecil ~2x).
# JEDA: tutup saja; jalankan ulang perintah yang SAMA (dengan -Lr yang sama) -> lanjut dari state.

param([Parameter(Mandatory = $true)][string]$Lr)

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\train_gpu_cepat.exe" `
    1337 `
    checkpoints/skala_d232.bin `
    adam_cosine `
    0.01 `
    4 `
    1.0 `
    64 `
    1.0 `
    0 `
    232 `
    928 `
    data/pretrain_dialog_colab.txt `
    data/pretrain_dialog_val.txt `
    2 `
    1 `
    0.02 `
    $Lr `
    data/vocab_cerita.bpe `
    2 `
    - `
    16 >> log_skala_d232.txt 2>&1
