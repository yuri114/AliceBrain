#!/bin/bash
cd "D:/Project Pribadi/AliceBrain"
while powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'uji_v44.py siapkan B' }" | grep -q uji_v44; do sleep 30; done
echo "B selesai $(date +%H:%M:%S)"; ls data/uji_bicara/mmi_v44B_pilih.txt || exit 2
python uji_v44.py siapkan D || exit 3
python uji_v44.py lembar || exit 4
python panel_juri.py buat v44 data/uji_bicara/pasangan_v44.tsv "C:/Users/yurim/AppData/Local/Temp/claude/07742a24bdc6412c/9496008a-f0a5-498b-aabc-8da8a554dab6/scratchpad/panel" || exit 5
echo "SELESAI $(date +%H:%M:%S)"
