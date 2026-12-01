# MODEL TERBALIK P(pesan | balasan) untuk MMI-bidi (13 Okt 2026). Opsi 1 pilihan user: peras d232 sampai semua opsi
# tertutup sebelum menambah kapasitas.
#
# Konteks: MMI-antiLM (log P(r|m) - 0,5 log P(r)) terbukti dua kali (v20 13:1, v19 19:2 di v6). Versi lebih kuat dari
# Li dkk. 2016 = MMI-bidi: skor = log P(r|m) + LAMBDA * log P(m|r) -- hadiahi balasan yang "menunjuk balik" ke isi pesan.
# Butuh model terbalik: SFT pada pasangan SFT k3 yang DITUKAR (balasan -> pesan), mulai dari k3_d232 (dasar juara),
# resep identik sft_k3_d232 (1 epoch, lr 3e-4, batch 16). Data: data/sft_k3_balik_{train,val}.bin (2.123.043 / 43.268).
# Ukuran: uji bicara v21 -- kolam calon juara yang SAMA (v6 & v7), MMI-antiLM lawan MMI-bidi (LAMBDA 0,5, ditetapkan sebelum
# hasil). UTAMA: nyambung bidi lawan antiLM di pesan v6.
#
# Ongkos perkiraan: ~132.700 langkah, ~1,5 jam di charger 220 W (~3,5 jam di 100 W).
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state (bobot ikut di state sejak 13 Okt).

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\latih_sft_gpu.exe" `
    checkpoints/k3_d232.bin `
    checkpoints/sft_balik_k3_d232.bin `
    data/sft_k3_balik_train.bin `
    data/sft_k3_balik_val.bin `
    1 `
    0.0003 `
    16 `
    0.01 `
    1337 >> log_sft_balik_k3_d232.txt 2>&1
