# Lanjutan jalankan_pengetahuan.ps1 sesudah SFT (pilih epoch + lembar v30), dipakai 12 Nov setelah perbaikan pembaca log UTF-16.
Set-Location "D:\Project Pribadi\AliceBrain"
python uji_fakta_claude.py pilih *> log_pengetahuan_pilih.txt
if ($LASTEXITCODE -ne 0) { exit 1 }
$ck = (Get-Content data\fakta_claude\terpilih.txt).Trim()
python uji_bicara.py siapkan30 $ck *> log_v30_siapkan.txt
if ($LASTEXITCODE -ne 0) { exit 1 }
foreach ($k in @(@("b10","10","checkpoints/sft_k4_d464.bin"), @("p10","10",$ck), @("bc","c","checkpoints/sft_k4_d464.bin"), @("pc","c",$ck))) {
    python pilih_mmi.py siapkan $k[0] data/uji_bicara/calon_v30.json $k[0] $k[1] $k[2] *>> log_v30_siapkan.txt
    if ($LASTEXITCODE -ne 0) { exit 1 }
}
python uji_bicara.py lembar30
