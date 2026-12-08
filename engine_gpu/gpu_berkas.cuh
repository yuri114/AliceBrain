#pragma once
// Utilitas berkas & cap versi bersama trainer GPU (audit 8 Des 2026).
//
// 1. CAP VERSI: build_gpu.ps1 menanam hash commit git lewat -DALICE_VERSI="<hash>[-dirty]". Tiap exe mencetaknya di awal
//    log, jadi setiap hasil bisa dilacak ke kode persisnya. Build tanpa skrip itu -> "tak-diketahui".
// 2. GANTI ATOMIK: pola lama `std::remove(tujuan); std::rename(tmp, tujuan);` punya celah -- bila proses dibunuh di antara
//    keduanya, berkas tujuan HILANG (dan trainer SFT lalu diam-diam mulai ulang dari awal). std::filesystem::rename
//    menimpa tujuan dalam satu langkah (di Windows lewat MoveFileEx + REPLACE_EXISTING), pola yang sama dgn simpan_model.
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>

#ifndef ALICE_VERSI
#define ALICE_VERSI "tak-diketahui"
#endif

inline bool ganti_atomik(const std::string& tmp, const std::string& tujuan) {
    std::error_code ec;
    std::filesystem::rename(tmp, tujuan, ec);
    if (ec) std::cerr << "!! gagal mengganti nama " << tmp << " -> " << tujuan << ": " << ec.message() << "\n";
    return !ec;
}

inline bool berkas_ada(const std::string& p) {
    std::error_code ec;
    return std::filesystem::exists(p, ec);
}
