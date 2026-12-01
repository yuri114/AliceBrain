# Pilot data PENGETAHUAN tulisan Claude (12 Nov 2026). Rancangan & ukuran yang ditetapkan sebelum training: docstring
# uji_fakta_claude.py dan komentar V30 di uji_bicara.py.
# 1. SFT lanjutan dari sft_k4_d464 pada data/sft_pengetahuan (fakta x4 + 60.000 sampel k4), 4 epoch, lr 2e-4, batch 16, wd 0,01,
#    seed 1337 (~18 rb langkah, ~35 menit di GPU normal).
# 2. Pilih epoch dgn aturan DEV (uji_fakta_claude.py pilih) -> data/fakta_claude/terpilih.txt.
# 3. Calon, MMI, dan lembar buta v30 dgn checkpoint terpilih.

Set-Location "D:\Project Pribadi\AliceBrain"
& ".\latih_sft_gpu.exe" `
    checkpoints/sft_k4_d464.bin `
    checkpoints/sft_pengetahuan_d464.bin `
    data/sft_pengetahuan.bin `
    data/audit_heldout/baru.bin `
    4 `
    0.0002 `
    16 `
    0.01 `
    1337 >> log_sft_pengetahuan_d464.txt 2>&1
if (-not (Select-String -Path log_sft_pengetahuan_d464.txt -Pattern "=== SFT selesai ===" -SimpleMatch -CaseSensitive -Quiet)) { exit 1 }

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
