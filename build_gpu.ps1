# Bangun exe GPU produksi AliceBrain dari kode di repo, dengan CAP VERSI (hash commit git) tertanam.
# 26 Des 2026: + -DGK_LN_F32 (PAKET 3 = PRODUKSI, ubah numerik, lolos validasi run penuh; cap -p3). 25 Des 2026 malam: + -DGK_PARSIAL_F32 (parsial split-K float, identik bit, keputusan user). 25 Des 2026: + paket 2 (-DGK_LN_V2 -DGK_ATN_V2 -DGK_ARENA -DGK_FFN_V2 -DGK_LOGIT_TEMPAT -DGK_MM_V3 -DGK_CABANG; identik bit dgn p1; cap -p2). 24 Des 2026: + -DGK_SIMPAN_F32 -DGK_MM_V2 (paket 1 optimasi, lolos validasi; cap versi berakhiran -p1). 23 Des 2026: + -DGK_MM_F32 -DGK_KEPALA_F32 (engine FP32). Dasar lama (13 Okt): -O2 -std=c++17 -Xcompiler /wd4819 -diag-suppress 221,177.
# Cap versi = "<hash>" bila pohon kerja bersih, "<hash>-dirty" bila ada perubahan belum di-commit.
# Pakai: powershell -ExecutionPolicy Bypass -File build_gpu.ps1 [folder_keluar=.]
param([string]$Keluar = ".")

Set-Location "D:\Project Pribadi\AliceBrain"
$hash = (git rev-parse --short HEAD).Trim()
$kotor = git status --porcelain -- engine engine_gpu tokenizer
if ($kotor) { $hash = "$hash-dirty" }
New-Item -ItemType Directory -Force $Keluar | Out-Null
$vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat"

$target = @(
    @("engine_gpu/train_gpu.cu",     "train_gpu_cepat.exe"),
    @("engine_gpu/latih_sft_gpu.cu", "latih_sft_gpu.exe"),
    @("engine_gpu/skor_sft_gpu.cu",  "skor_sft_gpu.exe"),
    @("engine_gpu/latih_dpo_gpu.cu", "latih_dpo_gpu.exe")
)
$gagal = 0
foreach ($t in $target) {
    $out = Join-Path $Keluar $t[1]
    cmd /c "call `"$vcvars`" x64 >nul 2>nul && nvcc -O2 -std=c++17 -Xcompiler /wd4819 -diag-suppress 221,177 -DGK_MM_F32 -DGK_KEPALA_F32 -DGK_SIMPAN_F32 -DGK_MM_V2 -DGK_LN_V2 -DGK_ATN_V2 -DGK_ARENA -DGK_FFN_V2 -DGK_LOGIT_TEMPAT -DGK_MM_V3 -DGK_CABANG -DGK_PARSIAL_F32 -DGK_LN_F32 -DALICE_VERSI=\`"$hash-p3\`" $($t[0]) -o `"$out`" 2>&1" | Select-String "error" | ForEach-Object { $_; $script:gagal = 1 }
    if (-not (Test-Path $out)) { Write-Output "GAGAL: $out"; $gagal = 1 } else { Write-Output "ok  $out  (versi $hash)" }
}
exit $gagal
