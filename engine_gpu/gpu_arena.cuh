// Arena alokasi PERMANEN (25 Des 2026, -DGK_ARENA). Buffer model/blok tak pernah dibebaskan, tapi tiap cudaMalloc
// dibulatkan driver: alokasi >1 MiB ke kelipatan 2 MiB (mis. R x d_model float = 1,39 MiB -> 2 MiB), alokasi kecil dikemas
// dgn sisa. Terukur di L4 d356 batch 16: 563 MiB diminta vs ~622 MiB terpakai. Arena memotong dari bongkahan besar dgn
// perataan 256 byte (= jaminan cudaMalloc) -> nilai & urutan hitung TIDAK berubah, hanya alamat.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <vector>

constexpr size_t GK_ARENA_BONGKAH = (size_t)16 << 20;   // bongkahan utk alokasi kecil
constexpr size_t GK_ARENA_HALAMAN = (size_t)2 << 20;

// Daftar ruang sisa (ekor halaman yg belum terpakai), first-fit, tak pernah digabung. Ruang sisa lama TIDAK dibuang saat
// alokasi besar datang (versi pertama yg hanya menyimpan satu bongkahan aktif membuang ~88 MiB).
struct GkArenaRuang { char* p; size_t sisa; };
struct GkArena { std::vector<GkArenaRuang> ruang; size_t diminta = 0, dipesan = 0; };
inline GkArena& gk_arena() { static GkArena a; return a; }

inline cudaError_t gk_arena_ambil(void** keluar, size_t s) {
    GkArena& a = gk_arena();
    s = (s + 255) & ~(size_t)255;
    a.diminta += s;
    for (auto& r : a.ruang)
        if (s <= r.sisa) { *keluar = r.p; r.p += s; r.sisa -= s; return cudaSuccess; }
    // Tak muat di ruang mana pun: pesan halaman baru (alokasi besar = halaman sendiri dibulatkan 2 MiB; kecil = bongkahan
    // 16 MiB). Ekornya masuk daftar ruang.
    const size_t dapat = ((s >= GK_ARENA_BONGKAH / 2 ? s : GK_ARENA_BONGKAH) + GK_ARENA_HALAMAN - 1) & ~(GK_ARENA_HALAMAN - 1);
    char* baru = nullptr;
    const cudaError_t e = cudaMalloc((void**)&baru, dapat);
    if (e != cudaSuccess) return e;
    a.dipesan += dapat;
    *keluar = baru;
    if (dapat > s) a.ruang.push_back({baru + s, dapat - s});
    return cudaSuccess;
}
template <class T> inline cudaError_t gk_tetap(T** keluar, size_t s) {
#ifdef GK_ARENA
    return gk_arena_ambil((void**)keluar, s);
#else
    return cudaMalloc((void**)keluar, s);
#endif
}
