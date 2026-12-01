# UJI PENYELARASAN TANPA SFT FAKTA LANJUTAN (17 Nov 2026). Bukan percobaan produksi.
# Latar: selaras (mode terakhir +4,6; mode balasan +5,1 p=0,021) mengalahkan KONTROL, tapi lawan v32 + MMI (nol training,
# patokan terkuat, dipakai uji bicara) SERI 41,0 vs 41,0: SFT fakta lanjutan di kedua lengan merusak manfaat MMI (41,0 -> 37,4)
# dan penyelarasan cuma memulihkannya. Pertanyaan: kalau SFT lanjutan hanya pada data k4 (tanpa mengulang fakta) dan kalimat
# tanya fakta dipakai HANYA sebagai slot pasangan NT-Xent (berbobot 0), apakah model mengalahkan v32 + MMI?
# Dua run dari v32, data/sft_selaras_train.bin, SFT hanya dari contoh [0, 35798) (= sampel k4; fakta mulai 35798), 2 epoch,
# lr 3e-4, batch 16, wd 0,01, seed 1337, exe latih_sft_selaras_gpu_k4.exe (opsi sft_n; sft_n 0 = perilaku lama):
#   kontrol_k4  lambda 0                                       -> checkpoints/selaras_k4_kontrol_d464_ep2.bin
#   selaras_k4  lambda 2, tau 0,1, P 8, seed_aux 4242, balasan -> checkpoints/selaras_k4_d464_ep2.bin
# TAFSIR (ditetapkan SEBELUM training):
#   CEK MANIPULASI: ukur_balasan.py DEV, selaras_k4 >= kontrol_k4 + 10 poin. Gagal -> JANGAN tafsir perilaku.
#   UTAMA: diag_dosis DEV MMI-top1, selaras_k4 lawan v32 (binomial berpasangan) -- MMI karena uji bicara memakai MMI:
#     >= +5 poin dan p < 0,05 -> penyelarasan MENGALAHKAN patokan terkuat; berikutnya uji bicara (dgn MMI).
#     selain itu (manipulasi lolos) -> penyelarasan tak menambah di atas MMI; jalur penyelarasan utk tahap bahasa DITUTUP.
#   ATRIBUSI (syarat menyebutnya tuas penyelarasan): DEV MMI selaras_k4 lawan kontrol_k4 searah dgn p < 0,05. Kalau UTAMA lolos
#     tapi atribusi tidak -> kenaikan dari SFT k4 lanjutan, bukan dari penyelarasan.
#   ONGKOS: val held-out `baru` selaras_k4 lawan v32 (2,0633) dan lawan kontrol_k4, batas wajar +0,05.
# Ongkos waktu (GPU 30 W): kontrol ~35 mnt, selaras ~55 mnt, skor 2 x ~55 mnt, cek manipulasi ~25 mnt. GPU normal ~1/2,4.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA. Training lanjut dari state. HATI-HATI: bila dijeda DI TENGAH pengukuran,
# hapus berkas skor setengah jadi data/uji_bicara/diag_dosis/skor_selaras_k4*.txt sebelum menjalankan ulang.

Set-Location "D:\Project Pribadi\AliceBrain"
function Latih($keluar, $log, $lambda) {
    $ok = (Test-Path $log) -and (Select-String -Path $log -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet)
    if (-not $ok) {
        & ".\latih_sft_selaras_gpu_k4.exe" checkpoints/sft_rehearsal_pt_d464.bin $keluar data/sft_selaras_train.bin `
            data/audit_heldout/baru.bin 2 0.0003 16 0.01 1337 data/sft_selaras_grup.txt $lambda 0.1 8 4242 0 balasan 35798 >> $log 2>&1
        $ok = Select-String -Path $log -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet
    }
    return $ok
}
if (-not (Latih "checkpoints/selaras_k4_kontrol_d464.bin" "log_sft_selaras_k4_kontrol.txt" 0)) { exit 1 }
if (-not (Latih "checkpoints/selaras_k4_d464.bin" "log_sft_selaras_k4.txt" 2)) { exit 1 }

$v = "checkpoints/sft_rehearsal_pt_d464.bin"; $k = "checkpoints/selaras_k4_kontrol_d464_ep2.bin"; $s = "checkpoints/selaras_k4_d464_ep2.bin"
# UTAMA (baris "DEV MMI"): selaras_k4 lawan v32. Lalu atribusi lawan kontrol_k4, efek SFT k4 sendiri, cek manipulasi.
python diag_dosis.py $v $s *> log_k4_diag.txt
python diag_dosis.py $k $s *>> log_k4_diag.txt
python diag_dosis.py $v $k *>> log_k4_diag.txt
python ukur_balasan.py $v $k $s *> log_k4_manip.txt
