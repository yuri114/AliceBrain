#!/usr/bin/env bash
# Versi Linux dari build_gpu.ps1: bangun exe produksi AliceBrain dengan cap versi (hash commit git) tertanam.
# - GPU (nvcc): flag sama dgn build Windows (-O2 -std=c++17 -diag-suppress 221,177), minus `-Xcompiler /wd4819` (MSVC).
# - CPU (g++): alat pipa uji (buat_sft, generate_konteks, generate_ringan); di Windows dibangun build_msvc.ps1
#   (cl /std:c++17 /O2 /openmp) -> di sini g++ -O2 -std=c++17 -fopenmp.
# Keluaran SENGAJA tetap bernama *.exe: Linux tak peduli ekstensi, dan puluhan skrip Python memanggil "./xxx.exe".
# Pakai: bash build_gpu.sh [folder_keluar=.]
# PRESISI (23 Des 2026): produksi = -DGK_MM_F32 -DGK_KEPALA_F32 (matmul blok & kepala keluaran FP32), lolos validasi run
#   penuh L4 d356 (HASIL_EKSPERIMEN.md "VONIS VALIDASI ENGINE"). Cap versi diberi akhiran "-f32" karena hash saja tak
#   memuat sakelar. Engine df64 lama: PRESISI=df64 bash build_gpu.sh
# PAKET 1 = PRODUKSI sejak 24 Des 2026 (lolos validasi run penuh, HASIL_EKSPERIMEN.md "VONIS VALIDASI PAKET 1"): PRESISI=p1 =
#   f32 + -DGK_SIMPAN_F32 -DGK_MM_V2 (kernel v2, bobot induk/state Adam/embedding/residual float, Adam terlebur, sinkronisasi
#   ditunda). Cap versi berakhiran "-p1" (exe cadangan build_uji/lama_p1/). Engine FP32: PRESISI=f32 (cadangan build_uji/lama_f32/).
# PAKET 2 = PRODUKSI sejak 25 Des 2026 (identik bit dgn p1, HASIL_EKSPERIMEN.md "PAKET 2"): PRESISI=p2 = p1 + LayerNorm v2, atensi terlebur & digabung lintas head,
#   arena VRAM, FFN & logit di tempat, matmul v3 (muat float4), dX/dW bersamaan di dua aliran. Identik bit dgn p1
#   (uji_presisi 272/320 = setara p1-lawan-p1). Cap versi "-p2".
#   25 Des malam: + parsial split-K float (GK_PARSIAL_F32), juga identik bit; keputusan user. Cap tetap "-p2".
# PAKET 3 = PRODUKSI sejak 26 Des 2026 (lolos validasi run penuh, HASIL_EKSPERIMEN.md "VONIS PAKET 3: SETARA"): PRESISI=p3 = p2 + LayerNorm
#   statistik float (GK_LN_F32, ubah numerik), ~21,8 ms/langkah. Cap versi "-p3" (exe cadangan p2 di build_uji/lama_p2/).
set -u
cd "$(dirname "$0")"
KELUAR="${1:-.}"
HASH="$(git rev-parse --short HEAD)"
if [ -n "$(git status --porcelain -- engine engine_gpu tokenizer generate_util.hpp buat_sft.cpp generate_konteks.cpp generate_ringan.cpp)" ]; then
    HASH="$HASH-dirty"
fi
PRESISI="${PRESISI:-p3}"
if [ "$PRESISI" = "f32" ]; then SAKELAR="-DGK_MM_F32 -DGK_KEPALA_F32"; HASH="$HASH-f32"
elif [ "$PRESISI" = "p1" ]; then SAKELAR="-DGK_MM_F32 -DGK_KEPALA_F32 -DGK_SIMPAN_F32 -DGK_MM_V2"; HASH="$HASH-p1"
elif [ "$PRESISI" = "p2" ]; then SAKELAR="-DGK_MM_F32 -DGK_KEPALA_F32 -DGK_SIMPAN_F32 -DGK_MM_V2 -DGK_LN_V2 -DGK_ATN_V2 -DGK_ARENA -DGK_FFN_V2 -DGK_LOGIT_TEMPAT -DGK_MM_V3 -DGK_CABANG -DGK_PARSIAL_F32"; HASH="$HASH-p2"   # 25 Des malam: + PARSIAL_F32 (identik bit, -1,1 ms -26 MiB; keputusan user)
elif [ "$PRESISI" = "p3" ]; then SAKELAR="-DGK_MM_F32 -DGK_KEPALA_F32 -DGK_SIMPAN_F32 -DGK_MM_V2 -DGK_LN_V2 -DGK_ATN_V2 -DGK_ARENA -DGK_FFN_V2 -DGK_LOGIT_TEMPAT -DGK_MM_V3 -DGK_CABANG -DGK_PARSIAL_F32 -DGK_LN_F32"; HASH="$HASH-p3"   # PRODUKSI 26 Des: LN float, lolos validasi penuh (SETARA)
elif [ "$PRESISI" = "p3bf16" ]; then SAKELAR="-DGK_MM_F32 -DGK_KEPALA_F32 -DGK_SIMPAN_F32 -DGK_MM_V2 -DGK_LN_V2 -DGK_ATN_V2 -DGK_ARENA -DGK_FFN_V2 -DGK_LOGIT_TEMPAT -DGK_MM_V3 -DGK_CABANG -DGK_PARSIAL_F32 -DGK_LN_F32 -DGK_MM_BF16 -arch=sm_86"; HASH="$HASH-p3bf16"   # A6 (1 Jan 2027, UJI, ubah numerik): p3 + matmul k1 tensor core bf16; butuh GPU Ampere+ (sm_80+)
elif [ "$PRESISI" = "df64" ]; then SAKELAR=""
else echo "PRESISI harus f32, p1, p2, p3, p3bf16 atau df64"; exit 1; fi
# 26 Des 2026 (paket 4, opsional): TABEL=1 -> konfig/S matmul per bentuk dari engine_gpu/gpu_mm_tabel.cuh (hasil sapu_mm.exe;
#   hanya berlaku di GPU tempat tabel diukur). ALAT=1 -> ikut bangun alat ukur: sapu_mm, bench_langkah, uji_presisi, uji_muon (GPU) dan
#   latih_vocab (CPU). Lihat PANDUAN.md.
SAKELAR_DASAR="$SAKELAR"
if [ "${TABEL:-0}" = "1" ]; then
    if [ "$PRESISI" = "df64" ] || [ "$PRESISI" = "f32" ]; then echo "TABEL=1 butuh PRESISI p1, p2 atau p3"; exit 1; fi
    SAKELAR="$SAKELAR -DGK_MM_TABEL"; HASH="$HASH-tabel"
fi
mkdir -p "$KELUAR"
gagal=0
bangun() {  # $1 = perintah compiler (tanpa -o), $2 = sumber, $3 = nama keluaran
    local out="$KELUAR/$3"
    rm -f "$out"
    $1 -DALICE_VERSI="\"$HASH\"" "$2" -o "$out" 2>&1 | grep -iw "error"
    if [ -f "$out" ]; then echo "ok  $out  (versi $HASH)"; else echo "GAGAL: $out"; gagal=1; fi
}
NVCC="nvcc -O2 -std=c++17 -diag-suppress 221,177 $SAKELAR"
GXX="g++ -O2 -std=c++17 -fopenmp"
bangun "$NVCC" engine_gpu/train_gpu.cu          train_gpu_cepat.exe
bangun "$NVCC" engine_gpu/latih_sft_gpu.cu      latih_sft_gpu.exe
bangun "$NVCC" engine_gpu/skor_sft_gpu.cu       skor_sft_gpu.exe
bangun "$NVCC" engine_gpu/skor_sft_gpu_batch.cu skor_sft_gpu_batch.exe
bangun "$NVCC" engine_gpu/latih_dpo_gpu.cu      latih_dpo_gpu.exe
bangun "$GXX"  buat_sft.cpp                     buat_sft.exe
bangun "$GXX"  generate_konteks.cpp             generate_konteks.exe
bangun "$GXX"  generate_ringan.cpp              generate_ringan.exe
if [ "${ALAT:-0}" = "1" ]; then
    NVCC_DASAR="nvcc -O2 -std=c++17 -diag-suppress 221,177 $SAKELAR_DASAR"
    if [ -n "$SAKELAR_DASAR" ] && [ "$PRESISI" != "f32" ]; then
        bangun "$NVCC_DASAR -DGK_MM_CATAT" engine_gpu/sapu_mm.cu sapu_mm.exe     # selalu TANPA tabel (pembanding = heuristik)
    fi
    bangun "$NVCC -Iengine_gpu" engine_gpu/bench_langkah.cu bench_langkah.exe
    bangun "$NVCC" engine_gpu/uji_presisi.cu   uji_presisi.exe
    bangun "$NVCC" engine_gpu/uji_muon.cu      uji_muon.exe       # A5 (31 Des 2026): Muon GPU lawan rujukan CPU
    bangun "g++ -O2 -std=c++17" tokenizer/latih_vocab.cpp latih_vocab.exe
fi
exit $gagal
