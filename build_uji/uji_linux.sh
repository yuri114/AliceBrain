#!/bin/bash
# Uji kesetaraan Linux lawan acuan Windows (8 Des 2026). Resep sama dgn T1-T3 uji_setara.sh; GPU berurutan (satu proses).
cd "$(dirname "$0")/.."
O=build_uji/out_linux; mkdir -p $O; X=build_uji/linux
SECONDS=0
$X/skor_sft_gpu.exe checkpoints/sft_k5_d464.bin data/uji_bicara/mmi_v49B.bin $O/skor.txt > $O/skor.log 2>&1; echo "skor keluar $? (${SECONDS}s)"
$X/latih_sft_gpu.exe checkpoints/k5_L4d356.bin $O/sft.bin data/sft_k5_train.bin data/sft_k5_val.bin \
   1 0.0003 16 0.01 1337 3200 > $O/sft.log 2>&1; echo "sft keluar $? (${SECONDS}s)"
for i in 1 2 3 4; do
  $X/train_gpu_cepat.exe 1337 $O/pt_$i.bin adam_cosine 0.01 2 1.0 64 1.0 0 356 1424 \
     build_uji/kecil_train.txt build_uji/kecil_val.txt 4 1 0.02 0.0012 data/vocab_cerita.bpe 4 - 16 > $O/pt_$i.log 2>&1
  echo "pretrain $i keluar $? (${SECONDS}s)"
done
echo SELESAI
