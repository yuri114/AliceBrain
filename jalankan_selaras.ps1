# UJI OBJEKTIF PENYELARASAN PARAFRASE (16 Nov 2026). Bukan percobaan produksi; checkpoint-nya tidak dipakai uji bicara.
# Pertanyaan: kalau dua kalimat tanya untuk fakta yang sama DIPAKSA berdekatan di keadaan yang memutuskan jawaban (LN akhir,
# token terakhir pesan), apakah fakta benar lebih sering terpilih untuk kalimat tanya BARU?
# Dua run SFT lanjutan dari v32 (sft_rehearsal_pt_d464), data & urutan IDENTIK (data/sft_selaras_train.bin: fakta latih
# v32 x2 + sampel k4 3x; data_prep/buat_sft_selaras.py), 2 epoch, lr 3e-4, batch 16, wd 0,01, seed 1337:
#   kontrol  lambda 0                              -> checkpoints/selaras_kontrol_d464_ep2.bin
#   selaras  lambda 2, tau 0,1, P 8, seed_aux 4242 -> checkpoints/selaras_d464_ep2.bin
# Trainer engine_gpu/latih_sft_selaras_gpu.cu (uji: test_sft_selaras.exe LOLOS; regresi lambda 0 = latih_sft_gpu).
# TAFSIR (ditetapkan SEBELUM training):
#   CEK MANIPULASI: probe_parafrase TERAKHIR/LN akhir DEV, selaras >= kontrol + 10 poin. Gagal -> objektif tak berpindah ke
#     kalimat baru (atau lambda terlalu lemah); JANGAN tafsir perilaku.
#   UTAMA: diag_dosis DEV top1 mentah, selaras lawan kontrol, binomial berpasangan:
#     >= +5 poin dan p < 0,05      -> objektif ADALAH tuas; berikutnya setel lambda lalu uji bicara.
#     selain itu (manipulasi lolos) -> representasi selaras tapi pemilihan tidak ikut; hambatan di pembacaan (readout).
#   ONGKOS: val held-out `baru` selaras - kontrol (log), batas wajar +0,05.
# Ongkos waktu (GPU 30 W): kontrol ~25 mnt, selaras ~50 mnt (2x urutan/langkah), pengukuran 2 x ~60 mnt. GPU normal ~1/2,4.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA. Training lanjut dari state. HATI-HATI: bila dijeda DI TENGAH pengukuran,
# hapus berkas skor setengah jadi data/uji_bicara/diag_dosis/skor_selaras*.txt sebelum menjalankan ulang.

Set-Location "D:\Project Pribadi\AliceBrain"
function Latih($keluar, $log, $lambda) {
    $ok = (Test-Path $log) -and (Select-String -Path $log -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet)
    if (-not $ok) {
        & ".\latih_sft_selaras_gpu.exe" checkpoints/sft_rehearsal_pt_d464.bin $keluar data/sft_selaras_train.bin `
            data/audit_heldout/baru.bin 2 0.0003 16 0.01 1337 data/sft_selaras_grup.txt $lambda 0.1 8 4242 >> $log 2>&1
        $ok = Select-String -Path $log -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet
    }
    return $ok
}
if (-not (Latih "checkpoints/selaras_kontrol_d464.bin" "log_sft_selaras_kontrol.txt" 0)) { exit 1 }
if (-not (Latih "checkpoints/selaras_d464.bin" "log_sft_selaras.txt" 2)) { exit 1 }

$k = "checkpoints/selaras_kontrol_d464_ep2.bin"; $s = "checkpoints/selaras_d464_ep2.bin"
# UTAMA: uji berpasangan selaras lawan kontrol. Lalu tabel dgn v32 (cache) sebagai konteks, lalu cek manipulasi.
python diag_dosis.py $k $s *> log_selaras_diag.txt
python diag_dosis.py checkpoints/sft_rehearsal_pt_d464.bin $k $s *>> log_selaras_diag.txt
python probe_parafrase.py checkpoints/sft_rehearsal_pt_d464.bin $k $s *> log_selaras_probe.txt
