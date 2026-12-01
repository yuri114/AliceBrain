# DIAGNOSTIK seq_len 64: apakah relasi kueri->jawaban BISA dipelajari sama sekali?
#
# KENAPA ADA
# ----------
# Ablasi di seq_len 32 memberi jurang ppl cuma 23,9 -> 24,3 (1,7%). Tapi itu TIDAK
# membuktikan relasi tidak penting, karena jendelanya lebih pendek dari pasangannya:
#
#     median panjang pasangan : 32,9 token
#     jendela pretraining     : 32 token
#     pasangan yang muat utuh : 45,2%
#
# Lebih dari separuh waktu model tidak bisa melihat kueri dan jawabannya sekaligus, jadi
# ablasi itu merusak sesuatu yang memang nyaris tidak pernah teramati. Menjalankan tugas
# semantik 7 jam di atas dasar itu akan menjawab pertanyaan yang jauh lebih sempit dari
# yang ditanyakan.
#
# Di seq_len 64, 90% pasangan muat utuh (persentil 90 = 45,8 token). Kalau relasi memang
# bisa dipelajari, jurang ppl HARUS melebar di sini. Kalau tetap ~0,4, relasi bukan
# tuasnya -- dan itu sudah jawabannya, tanpa perlu membayar 7 jam.
#
# SEED: kedua lengan memakai 1337. Ini sekaligus menutup confound seed yang tidak bisa
# dipulihkan dari run pretraining pertama (train_gpu.exe tidak pernah mencetak seed).
#
# Satu-satunya perbedaan antar lengan tetap: jawaban mana yang menyusul kueri mana.
# Semua argumen lain identik, termasuk seq_len 64 di keduanya.
#
# Dijalankan BERURUTAN, bukan bersamaan -- dua proses di satu GPU akan saling
# memperlambat dan membuat waktu per epoch tidak bisa dibandingkan.

Set-Location "D:\Project Pribadi\AliceBrain"

function Jalankan($korpus, $korpusVal, $ckpt, $log) {
    Write-Host "=== $ckpt ==="
    & ".\train_gpu.exe" `
        1337 `
        $ckpt `
        adam_cosine `
        0.01 `
        1 `
        1.0 `
        64 `
        1.0 `
        0.0 `
        116 `
        464 `
        $korpus `
        $korpusVal `
        2 `
        1 `
        0.02 `
        0.0006 `
        data/vocab_cerita.bpe `
        2 `
        *> $log
    Write-Host "selesai: $log"
}

Jalankan "data/pretrain_dialog.txt" "data/pretrain_dialog_val.txt" `
         "checkpoints/uji_pretrain_t64.bin" "log_uji_pretrain_t64.txt"

Jalankan "data/pretrain_dialog_acak.txt" "data/pretrain_dialog_val_acak.txt" `
         "checkpoints/uji_pretrain_acak_t64.bin" "log_uji_pretrain_acak_t64.txt"

Write-Host "=== DUA LENGAN SELESAI ==="
