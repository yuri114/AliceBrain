# SFT KONTRASTIF k3, d=232 (2 Nov 2026) -- resep juara sft_k3_d232 IDENTIK (k3_d232, data k3, 1 epoch, lr 3e-4,
# batch 16, wd 0,01, seed 1337); satu-satunya beda = LOSS: + lambda * engsel "balasan harus lebih mungkin di bawah
# pesannya sendiri daripada pesan contoh lain di batch, minimal `margin` nats/token" (latih_sft_gpu.cu, KONTRASTIF).
#
# KENAPA: v19 & v25 -- data unik tambahan tak menggerakkan nyambung; MMI (hukum balasan generik) konsisten menolong ->
# model sanggup menulis balasan khas tapi loss SFT tak pernah memintanya. Keputusan user 2 Nov: coba "ganti cara melatih".
#
# DITETAPKAN SEBELUM TRAINING: lambda = 0,5 (= lambda MMI), margin = 1,0 nats/token (patokan selisih val juara 0,437,
# k3_d232 0,372 -> engsel aktif di sebagian besar contoh). Tanpa penyetelan sesudah melihat hasil.
# Verifikasi mesin (2 Nov): lambda=0 tak bisa dibedakan dari exe lama (selisih = derau run-ke-run exe lama sendiri, val
# identik 2,1696); test_sft_kontras.exe LOLOS (gradien berbobot = jumlah per slot, beda relatif 6,5e-7). Uji asap 1000
# langkah: selisih val 0,372 -> 0,609 (engsel aktif 85%), val loss 2,2005 (lambda 0: 2,1696).
#
# Ukuran hasil: UJI BICARA v26 -- UTAMA nyambung calon PERTAMA (A) sft_kontras_k3_d232 lawan juara sft_k3_d232 di pesan v6
# (tujuannya model memilih balasan khas SENDIRI, tanpa MMI). Kedua: lengan M (MMI); v7; wajar (risiko: val loss naik).
#
# Ongkos perkiraan: 132.253 langkah x ~0,081 dtk = ~3 jam di P0 (1,9x SFT biasa); ~2,4x lebih lama bila GPU terkunci 30 W.
# JEDA: tutup saja; jalankan ulang perintah yang SAMA -> lanjut dari state (tiap 5.000 langkah).

Set-Location "D:\Project Pribadi\AliceBrain"

& ".\latih_sft_kontras_gpu.exe" `
    checkpoints/k3_d232.bin `
    checkpoints/sft_kontras_k3_d232.bin `
    data/sft_k3_train.bin `
    data/sft_k3_val.bin `
    1 `
    0.0003 `
    16 `
    0.01 `
    1337 `
    0 `
    0.5 `
    1.0 >> log_sft_kontras_k3_d232.txt 2>&1
