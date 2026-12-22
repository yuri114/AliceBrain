#!/bin/bash
cd "D:/Project Pribadi/AliceBrain"
while tasklist //FI "IMAGENAME eq latih_dpo_gpu.exe" | grep -qi latih_dpo_gpu; do sleep 60; done
echo "DPO2 berhenti $(date +%H:%M:%S)"; tail -6 log_dpo2_k5_d464.txt
grep -q "DPO selesai" log_dpo2_k5_d464.txt || { echo "DPO2 TIDAK selesai"; exit 2; }
ls -la checkpoints/dpo2_k5_d464.bin || exit 3
python uji_v45.py siapkan B || exit 4
python uji_v45.py siapkan D || exit 5
python uji_v45.py lembar || exit 6
python panel_juri.py buat v45 data/uji_bicara/pasangan_v45.tsv "C:/Users/yurim/AppData/Local/Temp/claude/07742a24bdc6412c/9496008a-f0a5-498b-aabc-8da8a554dab6/scratchpad/panel" || exit 7
echo "SELESAI $(date +%H:%M:%S)"
