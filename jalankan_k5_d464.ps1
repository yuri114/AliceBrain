# DATA UNIK untuk d464: korpus k5 (21 Okt 2026). Keputusan user (15 Okt): opsi (a) -- v24 menunjukkan d464 di k4
# (7,9 token unik/param) memberi KEFASIHAN tapi belum NYAMBUNG; tambah data unik sebelum menarik kesimpulan kapasitas.
#
# k5 = p01-p60 (600rb percakapan, 599.417 lolos saringan uji v5/v6/v7 & dev/ujian): pretrain_dialog_colab5.txt 310 MB
# (k4: 194 MB -> ~1,6x token). Tahap 5 (p37-p60): 1.142 topik baru (bobot 2) + topik tahap 4, generator kv-fp8 (prompt,
# model & aturan SAMA). SFT k5: 4.830.536 pasangan (val 98.483).
# Resep IDENTIK k4_d464 -- satu-satunya beda adalah DATA: d_model 464, d_ff 1856, 2 lapis, lr 1,2e-3, 4 epoch, batch 16,
# wd 0,01, seed 1337; lalu SFT k5 1 epoch (lr 3e-4).
# Ukuran: uji bicara v25 -- sft_k5_d464 lawan sft_k4_d464 (calon & MMI v24 dipakai ulang), lengan A dan M, pesan v6 + v7.
# UTAMA (ditetapkan sebelum hasil): nyambung M k5 lawan M k4 di v6.
#
# Ongkos perkiraan (charger 220 W): pretraining ~3,3 jam/epoch x 4 = ~13 jam (+ tokenisasi pertama), SFT ~8,6 jam
# (301rb langkah x 0,103 dtk) -> total ~22 jam. JEDA: aman kapan pun (bobot ikut di state); jalankan ulang perintah SAMA.

Set-Location "D:\Project Pribadi\AliceBrain"

$selesai = (Test-Path log_k5_d464.txt) -and (Select-String -Path log_k5_d464.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $selesai) {
    & ".\train_gpu_cepat.exe" `
        1337 `
        checkpoints/k5_d464.bin `
        adam_cosine `
        0.01 `
        4 `
        1.0 `
        64 `
        1.0 `
        0 `
        464 `
        1856 `
        data/pretrain_dialog_colab5.txt `
        data/pretrain_dialog_val.txt `
        2 `
        1 `
        0.02 `
        0.0012 `
        data/vocab_cerita.bpe `
        2 `
        - `
        16 >> log_k5_d464.txt 2>&1
    $selesai = Select-String -Path log_k5_d464.txt -Pattern "=== Selesai ===" -SimpleMatch -CaseSensitive -Quiet
}

if ($selesai) {
    & ".\latih_sft_gpu.exe" `
        checkpoints/k5_d464.bin `
        checkpoints/sft_k5_d464.bin `
        data/sft_k5_train.bin `
        data/sft_k5_val.bin `
        1 `
        0.0003 `
        16 `
        0.01 `
        1337 >> log_sft_k5_d464.txt 2>&1
}
