# BENTUK DATA SFT: saring pasangan yang balasannya bergantung pada riwayat tak terlihat (14 Okt 2026).
# Keputusan user: hentikan dulu pretraining d464 (dijeda di state 06.26, lanjutkan dengan jalankan_k4_d464.ps1), uji ulang SFT.
#
# Audit 14 Okt: SFT hanya melihat SATU pesan, padahal sebagian balasan menyambung ke giliran sebelumnya. Saringan
# data_prep/saring_sft_riwayat.py (kata isi JARANG, df < 0,5%) membuang 14,2% pasangan latih (408.060); cek acak 12 buangan:
# ~8-9 memang bergantung riwayat. Data: sft_k4s_train.bin (2.429.230 contoh) vs sft_k4_train.bin (2.830.009).
#
# Resep IDENTIK sft_k4_d232 (awal k4_d232, 1 epoch, lr 3e-4, batch 16, wd 0,01, seed 1337); val = sft_k4_val.bin ASLI
# supaya val loss sebanding dengan sft_k4_d232 (2,1224). Satu-satunya beda: isi data latih (dan ~14% lebih sedikit langkah).
# Ukuran: uji bicara -- sft_k4s_d232 lawan sft_k4_d232 (calon_v19 k6/k7 + mmi_k6/k7 dipakai ulang), lengan A dan M,
# pesan v6 + v7. UTAMA (ditetapkan sebelum hasil): nyambung M lawan M di v6; sekunder: A lawan A.
# Ongkos: ~1,7 jam (charger 220 W). JEDA: aman kapan pun; jalankan ulang perintah yang SAMA.

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\latih_sft_gpu.exe" `
    checkpoints/k4_d232.bin `
    checkpoints/sft_k4s_d232.bin `
    data/sft_k4s_train.bin `
    data/sft_k4_val.bin `
    1 `
    0.0003 `
    16 `
    0.01 `
    1337 >> log_sft_k4s_d232.txt 2>&1
