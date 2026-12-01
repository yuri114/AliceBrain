# Script build MSVC reusable buat AliceBrain -- Stage 2a deliverable (Migrasi MSVC).
# Pakai /openmp CLASSIC (vcomp, stabil/non-experimental) -- sempat coba
# /openmp:llvm dulu (backend LLVM, experimental) karena collapse() cuma
# didukung situ, TAPI 3 loop collapse(2) di tensor.hpp udah diganti flatten
# (index gabungan div/modulo, gak butuh collapse() lagi) -- diverifikasi
# bit-identik (g++ vs /openmp:llvm vs /openmp classic, SEMUA sama persis di
# skala kecil DAN skala produksi asli m=64,k=64,n=8000). Karena udah gak
# butuh collapse(), classic yang stabil lebih dipilih buat jangka panjang.
#
# Pemakaian: .\build_msvc.ps1 -Source train.cpp -Output train_msvc.exe
# Env var vcvarsall gak nempel antar panggilan tool terpisah -- makanya
# vcvarsall.bat WAJIB di-chain di command yang SAMA kayak cl.exe, tiap kali.

param(
    [Parameter(Mandatory=$true)][string]$Source,
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$ExtraFlags = ""
)

$vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat"
$cmd = "call `"$vcvars`" x64 && cl.exe /std:c++17 /EHsc /openmp /O2 $ExtraFlags $Source /Fe:$Output"
cmd /c $cmd
