# KORPUS TAHAP 3 (CAKUPAN LUAS), d=232 (5 Okt 2026) -- resep IDENTIK skala_d232 / k2_d232, beda HANYA korpus.
#
# Pertanyaan: apakah cakupan topik yang jauh lebih luas membuat d232 MENGGENERALISASI ke topik yang tetap belum
# pernah dilihat (pesan uji v6)? v14: di topik asing kedua model runtuh (~10% nyambung).
# Korpus: data/pretrain_dialog_colab3.txt (158,7 MB, ~54 jt token; p01-p27 = 269.746 percakapan + dialog lama;
# tahap 3 = 787 topik BARU tanpa tema v6, 70.000 percakapan; cek domain v6 terhadap tahap 3: log2 = -0,066, netral;
# percakapan berisi pesan v5/v6 persis dibuang). Val TETAP data/pretrain_dialog_val.txt.
# Resep: lr 2,4e-3, 4 epoch, batch 16, wd 0,01, seed 1337, d_model 232, d_ff 928, 2 lapis.
# Sesudahnya: jalankan_sft_k3_d232.ps1 -> uji bicara v15 (UTAMA di pesan v6) lawan sft_k2_d232.
#
# Ongkos perkiraan: tokenisasi pertama ~25 menit (cache .tok); ~840rb chunk/epoch -> ~40 menit/epoch di charger
# 220 W (P0), ~95 menit di charger kecil -> total ~3 jam / ~6,5 jam.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state.

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\train_gpu_cepat.exe" `
    1337 `
    checkpoints/k3_d232.bin `
    adam_cosine `
    0.01 `
    4 `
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
    16 >> log_k3_d232.txt 2>&1
