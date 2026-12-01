# SFT d116 (30 Sep 2026) -- UJI KAPASITAS DI BAWAH SFT.
#
# Pertanyaan: apakah ukuran model menolong BICARA begitu objektifnya benar? Uji kapasitas sebelumnya (v8: d232
# lawan d116, tanpa SFT) seri -- tapi saat itu model belum dilatih menjawab, jadi ukuran tak punya jalan untuk
# terlihat. Sesudah SFT, d232 naik ke 43/72 (v9). Di sini resep SFT1 yang SAMA PERSIS (data sft_train.bin
# 773.817 pasangan Colab, 1 epoch, lr 3e-4, batch 16, wd 0,01, seed 1337) diterapkan ke skala_d116
# (1.268.688 param, pipa pretraining identik dengan skala_d232) -> beda HANYA ukuran.
# CATATAN: lr 3e-4 sama untuk kedua ukuran (resep identik); d116 dipretrain di lr 2x lebih tinggi (4,8e-3 vs
# 2,4e-3), jadi lr SFT ini relatif lebih "dingin" untuk d116 -- dicatat sebagai keterbatasan, bukan disetel.
# Ukuran hasil: UJI BICARA v11 -- nyambung calon pertama sft_d116 lawan sft_d232 (calon v9, identik).
#
# Ongkos perkiraan: 48.364 langkah; ~20 menit di charger 220 W (P0), ~45 menit di charger kecil.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state (tiap 5.000 langkah).

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\latih_sft_gpu.exe" `
    checkpoints/skala_d116.bin `
    checkpoints/sft_d116.bin `
    data/sft_train.bin `
    data/sft_val.bin `
    1 `
    0.0003 `
    16 `
    0.01 `
    1337 >> log_sft_d116.txt 2>&1
