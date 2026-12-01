# SKALA, RUN 1/2: d=116 dengan PIPA BARU (29 Sep 2026).
#
# Dua fungsi sekaligus:
#  1. VALIDASI MULTI-EPOCH pipa baru (batch 16 + df64 + blok df64 + kepala lebur). Regresi sejauh ini
#     cuma 1 epoch di 7 MB; pola "defisit membesar" percobaan FP32 dulu baru tampak sesudah beberapa
#     epoch. Pembanding: generator Colab lama (resep IDENTIK kecuali batch 1 / lr 6e-4 / kernel double):
#     val 3,4533 / 3,3206 / 3,1843 / 3,0988 (ppl 22,2) -- checkpoints/uji_pretrain_colab.bin.
#  2. PATOKAN d=116 untuk run d=232 (pipa sama, beda HANYA ukuran) -> efek kapasitas bersih.
# Aturan (sebelum hasil): pipa baru LAYAK kalau val epoch 4 <= 3,0988 x 1,01 (= 3,1298).
#
# Korpus/val/vocab/seed sama dengan generator Colab. Cache .tok korpus sudah ada (tanpa tokenisasi ulang).
# Ongkos perkiraan (charger 220 W, P0): 1,43 ms/chunk -> ~10 menit/epoch x 4 = ~45 menit (charger kecil ~2x lebih lama).
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state (batch sama, WAJIB).

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\train_gpu_cepat.exe" `
    1337 `
    checkpoints/skala_d116.bin `
    adam_cosine `
    0.01 `
    4 `
    1.0 `
    64 `
    1.0 `
    0 `
    116 `
    464 `
    data/pretrain_dialog_colab.txt `
    data/pretrain_dialog_val.txt `
    2 `
    1 `
    0.02 `
    0.0048 `
    data/vocab_cerita.bpe `
    2 `
    - `
    16 >> log_skala_d116.txt 2>&1
