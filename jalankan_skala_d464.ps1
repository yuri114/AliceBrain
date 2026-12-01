# SKALA d=464 (30 Sep 2026) -- pretraining, opsi 1 (korpus yang ada, lebih banyak epoch).
#
# d_model 464, d_ff 1856, 2 lapis, 8,93 jt param. Korpus Colab 23,16 jt token = ~2,6 token/param per epoch ->
# 6 epoch (~16 token/param total; d232 dapat 29 dalam 4 epoch). Kurva val PER EPOCH adalah diagnosis utama:
# kalau val mendatar/naik jauh sebelum epoch 6 -> d464 kekurangan data -> opsi 2 (tambah korpus Colab).
# Pembanding val di korpus yang sama: skala_d232 ep1-4 3,0382/2,8790/2,7696/2,7081; skala_d116 2,9308 (ep4).
# lr DIISI dari jalankan_skala_lr464.ps1 (aturan: val terendah).
# Sesudah ini: jalankan_sft_d464.ps1 (resep SFT1 identik), lalu uji bicara v12 lawan sft_d232.
#
# Ongkos perkiraan (charger 220 W, P0): 6,8 ms/chunk -> ~42 menit/epoch x 6 = ~4,2 jam (charger kecil ~2x).
# JEDA: tutup saja; jalankan ulang perintah yang SAMA (dengan -Lr yang sama) -> lanjut dari state.

param([Parameter(Mandatory = $true)][string]$Lr)

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\train_gpu_cepat.exe" `
    1337 `
    checkpoints/skala_d464.bin `
    adam_cosine `
    0.01 `
    6 `
    1.0 `
    64 `
    1.0 `
    0 `
    464 `
    1856 `
    data/pretrain_dialog_colab.txt `
    data/pretrain_dialog_val.txt `
    2 `
    1 `
    0.02 `
    $Lr `
    data/vocab_cerita.bpe `
    2 `
    - `
    16 >> log_skala_d464.txt 2>&1
