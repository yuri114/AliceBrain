# PILOT C: FAKTA DI KONTEKS (17 Nov 2026). Bukan produksi. Disetujui user ("tolong siapkan dan langsung jalankan").
# Latar: A1/A2 (uji_pencari_fakta.py, uji_gerbang_kalibrasi.py): BM25 memilih fakta benar DEV 73,8% lawan v32 MMI 41,0%, model
# sebagai pemilih merusak, gerbang skor BM25 >= 15,123 (v10 88/92). v32 belum bisa memakai fakta di konteks (nll salin 1,83).
# Pertanyaan: bisakah SFT singkat mengajari model MEMAKAI fakta yang ditempel di konteks (dan MENGABAIKAN fakta tak relevan)?
# Satu run: SFT lanjutan dari v32 yang diperpanjang ke T 128 (perpanjang_posisi.py salin; skor <= 64 token identik persis),
# data/sft_konteks_train.bin = baris IDENTIK kontrol uji selaras (k4 36.444 + fakta latih x2) + konteks gerbang BM25
# (data_prep/buat_sft_konteks.py; 31% baris berkonteks, k4 9,6% dapat fakta tak relevan, fakta 94,3% dapat faktanya sendiri).
# Resep = kontrol: 2 epoch, lr 3e-4, batch 16, wd 0,01, seed 1337, val held-out `baru`. Exe produksi latih_sft_gpu.exe.
# Pembanding: v32 (MMI) dan kontrol = checkpoints/selaras_kontrol_d464_ep2.bin (data & resep sama, TANPA konteks, T 64).
# TAFSIR (ditetapkan SEBELUM training):
#   UTAMA: DEV top1 MENTAH pilot (konteks gerbang BM25) lawan v32 MMI-top1, binomial berpasangan:
#     >= +10 poin dan p < 0,05 -> model BELAJAR memakai fakta di konteks; jalan penuh (pretraining T 128 + SFT resep v32)
#                                 layak -- butuh aba-aba.
#     selain itu               -> SFT singkat tak cukup untuk memakai konteks; catat, jangan langsung ke jalan penuh.
#   ATRIBUSI: pilot lawan kontrol (DEV mentah) searah dgn p < 0,05 (kenaikan dari konteks, bukan SFT lanjutan).
#   KONTROL ABAIKAN: held-out `baru`, baris yg mendapat konteks: nll/token dgn konteks - tanpa konteks <= +0,05.
#   ONGKOS: held-out tanpa konteks pilot lawan kontrol (2,1714) <= +0,05; lawan v32 (2,0633) dilaporkan.
#   Dilaporkan (bukan vonis): rincian konteks benar / salah / tanpa konteks; V10; MMI pilot.
# Ongkos waktu (GPU 30 W): SFT ~1-1,5 jam (T 128 ~2x per langkah), pengukuran ~1 jam.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA. HATI-HATI: bila dijeda DI TENGAH pengukuran, hapus berkas skor setengah
# jadi data/uji_bicara/diag_dosis/skor_*konteks_pilot*.txt dan skor_baru*_konteks_pilot*.txt sebelum menjalankan ulang.

Set-Location "D:\Project Pribadi\AliceBrain"
$awal = "checkpoints/sft_rehearsal_pt_d464_t128.bin"
if (-not (Test-Path $awal)) { python perpanjang_posisi.py checkpoints/sft_rehearsal_pt_d464.bin $awal 128 salin; if ($LASTEXITCODE -ne 0) { exit 1 } }
$log = "log_sft_konteks_pilot.txt"
$ok = (Test-Path $log) -and (Select-String -Path $log -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $ok) {
    & ".\latih_sft_gpu.exe" $awal checkpoints/konteks_pilot_d464.bin data/sft_konteks_train.bin data/audit_heldout/baru.bin `
        2 0.0003 16 0.01 1337 >> $log 2>&1
    $ok = Select-String -Path $log -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet
}
if (-not $ok) { exit 1 }
python uji_konteks.py checkpoints/konteks_pilot_d464_ep2.bin *> log_konteks_pilot.txt
