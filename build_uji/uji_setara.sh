#!/bin/bash
# Uji kesetaraan & keamanan exe (audit 8 Des 2026). lama = exe 13 Okt di akar repo; head = kode git HEAD tanpa ubahan;
# baru = HEAD + perbaikan audit. Korpus KECIL (potongan awal korpus k5) supaya tiap run cuma beberapa menit.
cd "$(dirname "$0")/.."
O=build_uji/out; rm -rf $O; mkdir -p $O
python - <<'PY'
src = open("data/pretrain_dialog_colab5.txt", "rb").read(1500000); src = src[:src.rfind(b"\n") + 1]
open("build_uji/kecil_train.txt", "wb").write(src)
v = open("data/pretrain_dialog_val.txt", "rb").read(200000); v = v[:v.rfind(b"\n") + 1]
open("build_uji/kecil_val.txt", "wb").write(v)
PY
exe() { if [ $1 = lama ] || [ $1 = lama2 ]; then echo .; else echo build_uji/$1; fi; }
pt() {  # $1 label, $2 path ckpt
  $(exe $1)/train_gpu_cepat.exe 1337 $2 adam_cosine 0.01 2 1.0 64 1.0 0 356 1424 \
     build_uji/kecil_train.txt build_uji/kecil_val.txt 4 1 0.02 0.0012 data/vocab_cerita.bpe 4 - 16
}
for nm in lama lama2 head baru; do
  pt $nm $O/pt_$nm.bin > $O/pt_$nm.log 2>&1; echo "T1 pretrain $nm keluar $?"
done
for nm in lama head baru; do
  $(exe $nm)/latih_sft_gpu.exe checkpoints/k5_L4d356.bin $O/sft_$nm.bin data/sft_k5_train.bin data/sft_k5_val.bin \
     1 0.0003 16 0.01 1337 3200 > $O/sft_$nm.log 2>&1; echo "T2 sft $nm keluar $?"
  $(exe $nm)/skor_sft_gpu.exe checkpoints/sft_k5_d464.bin data/uji_bicara/mmi_v49B.bin $O/skor_$nm.txt > $O/skor_$nm.log 2>&1
  echo "T3 skor $nm keluar $?"
done
echo "== T1-T3 perbandingan byte (identik = tak ada keluaran dari cmp)"
for f in pt_X.bin pt_X_terakhir.bin; do
  for nm in lama2 head baru; do cmp $O/${f/X/lama} $O/${f/X/$nm} && echo "  $f lama == $nm"; done
done
for nm in head baru; do cmp $O/sft_lama.bin $O/sft_$nm.bin && echo "  sft lama == $nm"; done
for nm in head baru; do cmp $O/skor_lama.txt $O/skor_$nm.txt && echo "  skor lama == $nm"; done
echo "== T4 jeda-lanjut (baru): bunuh sesudah state epoch 1 tertulis, lanjutkan, bandingkan dgn run utuh"
pt baru $O/ptj.bin > $O/ptj.log 2>&1 &
while [ ! -f $O/ptj_state.bin ]; do sleep 1; done; sleep 5
{ taskkill //F //IM train_gpu_cepat.exe || pkill -f train_gpu_cepat.exe; } > /dev/null 2>&1; wait
pt baru $O/ptj.bin >> $O/ptj.log 2>&1; echo "  lanjut keluar $?"
grep -a -c "Lanjut:" $O/ptj.log | sed 's/^/  baris Lanjut: /'
cmp $O/pt_baru_terakhir.bin $O/ptj_terakhir.bin && echo "  ptj_terakhir == pt_baru_terakhir (jeda-lanjut identik)"
cmp $O/pt_baru.bin $O/ptj.bin && echo "  ptj == pt_baru"
echo "== T5 penolakan mulai ulang diam-diam (SFT baru)"
cp checkpoints/k5_L4d356.bin $O/sftx_terakhir.bin
build_uji/baru/latih_sft_gpu.exe checkpoints/k5_L4d356.bin $O/sftx.bin data/sft_k5_train.bin data/sft_k5_val.bin \
   1 0.0003 16 0.01 1337 3200 > $O/sftx.log 2>&1; echo "  _terakhir tanpa state: keluar $? (harus 1)"
head -c 1000 /dev/urandom > $O/sfty_sft_state.bin
build_uji/baru/latih_sft_gpu.exe checkpoints/k5_L4d356.bin $O/sfty.bin data/sft_k5_train.bin data/sft_k5_val.bin \
   1 0.0003 16 0.01 1337 3200 > $O/sfty.log 2>&1; echo "  state rusak: keluar $? (harus 1)"
echo "== T6 bentuk checkpoint tak cocok saat lanjut (pretrain baru, d_model 352)"
cp $O/pt_baru_terakhir.bin $O/ptb_terakhir.bin
build_uji/baru/train_gpu_cepat.exe 1337 $O/ptb.bin adam_cosine 0.01 2 1.0 64 1.0 0 352 1424 \
   build_uji/kecil_train.txt build_uji/kecil_val.txt 4 1 0.02 0.0012 data/vocab_cerita.bpe 4 - 16 > $O/ptb.log 2>&1
echo "  keluar $? (harus 1)"
echo "== T7 jeda TEPAT di batas siklus (1 epoch/siklus, 2 siklus): utuh lawan jeda-lanjut, exe lama & baru"
pts() {  # $1 label exe, $2 path ckpt
  $(exe $1)/train_gpu_cepat.exe 1337 $2 adam_cosine 0.01 1 1.0 64 1.0 0 356 1424 \
     build_uji/kecil_train.txt build_uji/kecil_val.txt 4 2 0.02 0.0012 data/vocab_cerita.bpe 4 - 16
}
for nm in lama baru; do
  pts $nm $O/s_${nm}_utuh.bin > $O/s_${nm}_utuh.log 2>&1
  pts $nm $O/s_${nm}_jeda.bin > $O/s_${nm}_jeda.log 2>&1 &
  while [ ! -f $O/s_${nm}_jeda_state.bin ]; do sleep 1; done; sleep 2
  { taskkill //F //IM train_gpu_cepat.exe || pkill -f train_gpu_cepat.exe; } > /dev/null 2>&1; wait
  pts $nm $O/s_${nm}_jeda.bin >> $O/s_${nm}_jeda.log 2>&1
  grep -a "Lanjut:" $O/s_${nm}_jeda.log | sed "s/^/  $nm: /"
  if cmp -s $O/s_${nm}_utuh_terakhir.bin $O/s_${nm}_jeda_terakhir.bin; then echo "  $nm: utuh == jeda-lanjut"; else echo "  $nm: utuh BEDA dgn jeda-lanjut"; fi
done
echo SELESAI
