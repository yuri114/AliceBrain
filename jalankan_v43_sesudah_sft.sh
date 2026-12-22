#!/bin/bash
# Menunggu SFT B5 selesai, lalu: gerbang pendamping b5sft -> v43 siapkan -> lembar -> berkas juri panel.
cd "D:/Project Pribadi/AliceBrain"
while tasklist //FI "IMAGENAME eq latih_sft_gpu.exe" | grep -qi latih_sft_gpu; do sleep 60; done
echo "SFT berhenti $(date +%H:%M:%S)"
powershell -NoProfile -Command "Get-Content log_sft_k5x_d464.txt -Tail 3"
if ! powershell -NoProfile -Command "Select-String -Path log_sft_k5x_d464.txt -Pattern 'SFT selesai' -Quiet" | grep -qi true; then
  echo "SFT TIDAK selesai (berhenti di tengah) -> berhenti"; exit 2; fi
ls -la checkpoints/sft_k5x_d464.bin || exit 3
python ukur_peras.py b5sft || exit 4
python uji_v43.py siapkan || exit 5
python uji_v43.py lembar || exit 6
python panel_juri.py buat v43 data/uji_bicara/pasangan_v43.tsv "C:/Users/yurim/AppData/Local/Temp/claude/07742a24bdc6412c/9496008a-f0a5-498b-aabc-8da8a554dab6/scratchpad/panel" || exit 7
echo "SELESAI $(date +%H:%M:%S)"
