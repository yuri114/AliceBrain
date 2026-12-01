# UJI OBJEKTIF SELARAS MODE BALASAN (16 Nov 2026). Bukan percobaan produksi; checkpoint-nya tidak dipakai uji bicara.
# Latar: selaras mode terakhir (NT-Xent di token terakhir pesan) menyelaraskan representasi (galeri penuh 34,5 -> 50,0) tapi
# top1 DEV cuma +4,6 (p=0,064); analisis_tertukar: hanya 10-20% salah pilih = fakta tetangga -> pemilihan tidak lewat posisi
# itu. Token jawaban 2-3 (tempat pemilihan) diramal dari posisi BALASAN yang membaca pesan lewat atensi.
# Pertanyaan: kalau keadaan di posisi jawaban 1-4 dipaksa sama untuk dua kalimat tanya fakta yang sama, DAN berbeda untuk
# pertanyaan fakta lain yang disambung jawaban YANG SAMA (pengecoh keras), apakah fakta benar lebih sering terpilih untuk
# kalimat tanya BARU?
# Satu run SFT lanjutan dari v32, data & urutan IDENTIK dgn kontrol yang SUDAH ADA (checkpoints/selaras_kontrol_d464_ep2.bin):
#   balasan  lambda 2, tau 0,1, P 8 (3P slot), seed_aux 4242, mode balasan -> checkpoints/selaras_balasan_d464_ep2.bin
# Trainer engine_gpu/latih_sft_selaras_gpu.cu (uji test_sft_selaras.exe LOLOS: NT-Xent umum FD 2,6e-7, gradcheck mode
# balasan median 5e-4; regresi: mode terakhir exe baru = exe lama).
# TAFSIR (ditetapkan SEBELUM training):
#   CEK MANIPULASI: ukur_balasan.py DEV (positif lawan 30 pengecoh berjawaban sama, acak 3,2%), balasan >= kontrol + 10 poin.
#     Gagal -> objektif tak berpindah ke kalimat baru; JANGAN tafsir perilaku.
#   UTAMA: diag_dosis DEV top1 mentah, balasan lawan kontrol, binomial berpasangan:
#     >= +5 poin dan p < 0,05      -> posisi balasan ADALAH jalur pemilihan yg bisa dilatih; berikutnya setel lambda, uji bicara.
#     selain itu (manipulasi lolos) -> keadaan balasan selaras tapi pemilihan tetap tidak ikut; jalur objektif-penyelarasan
#                                      DITUTUP (dua posisi sudah dicoba).
#   SEKUNDER (dilaporkan, bukan vonis): balasan lawan selaras mode terakhir; analisis_tertukar balasan.
#   ONGKOS: val held-out `baru` balasan - kontrol (log), batas wajar +0,05.
# Ongkos waktu (GPU normal ~85 W): training ~35 mnt, pengukuran ~45 mnt. Di 30 W kira-kira 2,4x.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA. Training lanjut dari state. HATI-HATI: bila dijeda DI TENGAH pengukuran,
# hapus berkas skor setengah jadi data/uji_bicara/diag_dosis/skor_selaras_balasan*.txt sebelum menjalankan ulang.

Set-Location "D:\Project Pribadi\AliceBrain"
$log = "log_sft_selaras_balasan.txt"
$ok = (Test-Path $log) -and (Select-String -Path $log -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet)
if (-not $ok) {
    & ".\latih_sft_selaras_gpu.exe" checkpoints/sft_rehearsal_pt_d464.bin checkpoints/selaras_balasan_d464.bin `
        data/sft_selaras_train.bin data/audit_heldout/baru.bin 2 0.0003 16 0.01 1337 data/sft_selaras_grup.txt 2 0.1 8 4242 0 balasan >> $log 2>&1
    $ok = Select-String -Path $log -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet
}
if (-not $ok) { exit 1 }

$v = "checkpoints/sft_rehearsal_pt_d464.bin"; $k = "checkpoints/selaras_kontrol_d464_ep2.bin"
$t = "checkpoints/selaras_d464_ep2.bin"; $b = "checkpoints/selaras_balasan_d464_ep2.bin"
# UTAMA: balasan lawan kontrol. Lalu sekunder lawan selaras-terakhir, tabel lengkap (lawan v32), cek manipulasi, jenis salah.
python diag_dosis.py $k $b *> log_balasan_diag.txt
python diag_dosis.py $t $b *>> log_balasan_diag.txt
python diag_dosis.py $v $k $t $b *>> log_balasan_diag.txt
python ukur_balasan.py $k $t $b *> log_balasan_manip.txt
python analisis_tertukar.py $k $b *> log_balasan_tertukar.txt
