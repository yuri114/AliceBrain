# Migrasi AliceBrain ke Linux (Arch)

Ditulis 21 Des 2026 dari Windows. Semua langkah di bawah BELUM pernah dijalankan di Linux; kerjakan berurutan dan
berhenti bila satu langkah gagal.

## 0. Sebelum meninggalkan Windows

- Tidak ada run yang sedang jalan (terakhir dicek 21 Des). Jangan memulai run di Windows lalu melanjutkannya di Linux:
  `std::shuffle` / `uniform_real_distribution` berbeda antara MSVC dan libstdc++, jadi resume lintas OS di tengah epoch
  melompati chunk yang salah.
- Commit terakhir harus sudah di-push (`git status -sb` tidak menampilkan `ahead`).

## 1. Memori Claude Code

Memori proyek ada di Windows:
`C:\Users\yurim\.claude\projects\d--Project-Pribadi-Project-Alice\memory\`

Di Linux, nama folder proyek diturunkan dari path tempat `claude` dijalankan (tiap karakter selain huruf/angka jadi `-`).
Cara paling aman:
1. Jalankan `claude` sekali di folder proyek Linux, lalu keluar.
2. Lihat folder baru di `~/.claude/projects/` (mis. `-home-<user>-Project-Pribadi-Project-Alice`).
3. Salin seluruh isi folder `memory/` Windows ke `~/.claude/projects/<folder-baru>/memory/`.

Catatan: isi memori menyebut path Windows (`D:\...`, `C:\...`); itu catatan sejarah, bukan path yang berlaku di Linux.

## 2. Kode

Clone dari GitHub ke partisi ext4 (bukan langsung di NTFS D:):

    git clone https://github.com/yuri114/AliceBrain.git

## 3. Toolchain

- Driver NVIDIA + CUDA Toolkit (`nvcc`), `g++` dengan OpenMP, Python 3 + numpy (+ scipy untuk beberapa analisis).
- Cek GPU dan daya:

      nvidia-smi
      nvidia-smi -q -d POWER     # "Current Power Limit": di Windows sering terkunci 30 W dari maks 100 W

  Laptop NVIDIA di Linux: Dynamic Boost butuh layanan `nvidia-powerd`. Catat batas dayanya; ini faktor kecepatan terbesar.

## 4. Data inti (~2,6 GB dari 41 GB)

Salin dari D: (NTFS bisa di-mount di Linux) ke folder repo dengan struktur yang SAMA:

    data/pretrain_dialog_colab5.txt  (+ .tok)      korpus k5, 325 MB; .tok = cache token, ikut disalin
    data/pretrain_dialog_val.txt     (+ .tok)
    data/vocab_cerita.bpe
    data/sft_k5_train.bin  data/sft_k5_val.bin
    data/topik_tahap4.txt  data/topik_tahap5.txt
    data/uji_bicara/                                set pesan & hasil uji bicara (616 MB)
    data/colab_ragam/                               set kontrol bersih + skor (210 MB)
    checkpoints/sft_k5_d464.bin  k5_d464.bin  dpo3_k5_d464.bin
    checkpoints/sft_k5_L4d356.bin  k5_L4d356.bin
    checkpoints/sft_k5f_d696.bin  k5f_d696.bin

Sisanya biarkan di D:, salin bila dibutuhkan.

## 5. Build

    bash build_gpu.sh build_uji/linux

Membangun 5 exe GPU + 3 alat CPU (buat_sft, generate_konteks, generate_ringan). Nama tetap `*.exe` supaya skrip Python
tidak perlu diubah. Peringatan/error kecil dari g++ yang dulu diterima MSVC mungkin muncul -- perbaiki satu per satu.
Bila semua lolos, ulangi tanpa argumen (`bash build_gpu.sh`) untuk memasang di akar repo.

## 6. Uji kesetaraan (WAJIB sebelum run besar)

Training GPU tidak deterministik, jadi uji dgn SEBARAN, bukan perbandingan byte. Jalankan pretraining kecil yang sama
dgn uji 8 Des (resep L4 d356, korpus 1,5 MB, 2 epoch; lihat `build_uji/uji_setara.sh` & `uji_derau.sh`, ganti `.`
dengan folder exe Linux) 3-4 kali. Acuan Windows: val akhir rata 3,930, sd ~0,004 (8 run). Lalu SFT kecil
(`maks_contoh_train=3200`): acuan Windows latih 1,9117 / val 1,9184.

## 7. Hal yang perlu diwaspadai

- 4 skrip Python berisi path Windows yang dipatri: `analisis_ragam.py`, `cek_alat_vs_manusia.py`,
  `data_prep/buat_korpus_cerita.py`, `data_prep/buat_korpus_ln.py`.
- Skrip Python yang menulis berkas teks TANPA `newline="\n"` menghasilkan CRLF di Windows tapi LF di Linux. Bila berkas
  itu masuk tokenizer (vocab_cerita dilatih dgn teks ber-CRLF), hasil token bisa berbeda -- cek sebelum membuat data baru.
- Resep `jalankan_*.ps1` bisa dijalankan dgn PowerShell Linux (`pwsh`) setelah `.\x.exe` -> `./x.exe`, atau ditulis ulang
  dalam bash; cukup resep yang masih dipakai.
- `buat_sft_konteks.exe` (dipakai jalur fakta/BM25 lama) TIDAK punya sumber di repo -- jalur itu tak bisa dibangun ulang.
- Perbandingan A/B ketat: kedua lengan dilatih di OS yang sama (pembanding Windows yang ada: d464, L4 d356, d696).
