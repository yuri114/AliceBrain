// Pengacakan urutan data yang SAMA di semua OS (21 Des 2026).
// std::shuffle tidak dibakukan standar C++: MSVC dan libstdc++ memberi urutan BERBEDA dari seed yang sama. Di uji
// kecil itu menggeser val 3,930 -> 3,960, jadi A/B lintas OS tidak adil. Fungsi ini meniru std::shuffle MSVC yang dipakai
// semua run Windows (sisa bagi dgn penolakan, 1 tarikan 32-bit per elemen); bukti: MIGRASI_LINUX.md bagian 8.
#pragma once
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

inline void acak_urutan(std::vector<int>& u, std::mt19937& rng) {
    const uint64_t maks = 0xffffffffull;
    for (uint64_t t = 1; t < u.size(); ++t) {
        const uint64_t n = t + 1;
        uint64_t r;
        do { r = rng(); } while (!(r / n < maks / n || maks % n == n - 1));   // tolak ekor yang tak rata
        const uint64_t j = r % n;
        if (j != t) std::swap(u[t], u[j]);
    }
}
