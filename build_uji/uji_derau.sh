#!/bin/bash
# Run ulang pretraining kecil (resep T1) utk mengukur sebaran antar-run: lama (13 Okt) lawan baru.
cd "$(dirname "$0")/.."
O=build_uji/out
for i in 3 4; do
  for nm in lama baru; do
    if [ $nm = lama ]; then D=.; else D=build_uji/baru; fi
    rm -f $O/pt_${nm}${i}*.bin
    $D/train_gpu_cepat.exe 1337 $O/pt_${nm}${i}.bin adam_cosine 0.01 2 1.0 64 1.0 0 356 1424 \
       build_uji/kecil_train.txt build_uji/kecil_val.txt 4 1 0.02 0.0012 data/vocab_cerita.bpe 4 - 16 > $O/pt_${nm}${i}.log 2>&1
    echo "$nm$i keluar $?"
  done
done
echo SELESAI
