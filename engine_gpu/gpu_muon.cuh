// ============================================================================
// A5 MUON (31 Des 2026, kandidat lintasan uji algoritma) -- optimizer untuk MATRIKS BLOK; sisanya tetap Adam.
//
// Muon (Jordan dkk. 2024; skala pembaruan menurut Moonlight, Liu dkk. 2025):
//   M  <- mu M + g                          (momentum, mu = 0,95; g = gradien x skala tunda x faktor clip)
//   U  =  g + mu M                          (Nesterov)
//   O  =  NS5(U / ||U||_F)                  (Newton-Schulz kuintik 5 iterasi -> U "diortogonalkan": nilai singular ~1)
//   W  <- W - lr (0,2 sqrt(max(r,c)) O + wd W)
// Skala 0,2 sqrt(max(r,c)) membuat RMS pembaruan ~0,2 = kisaran RMS pembaruan AdamW, sehingga LR & wd Adam (0,0012 / 0,01)
// dipakai ULANG tanpa sapuan -- sesuai aturan lintasan uji (LR tidak disetel ulang per kandidat).
//
// Yang memakai Muon: W_q, W_k, W_v (masing-masing SATU matriks d x d utuh, gabungan semua head -- seperti modded-nanogpt,
// bukan per head), W_o, W_ff1, W_ff2 tiap blok. Yang tetap Adam (kernel gk_adam_lebur yang sama, elemen demi elemen
// identik): emb_karakter (merangkap proyeksi keluaran), emb_posisi, semua LayerNorm, semua bias, b_out. Norma gradien
// untuk clip tetap dihitung atas SEMUA parameter (tabel segmen Adam penuh), jadi clip identik dgn jalur Adam.
//
// State: momentum Muon disimpan di GpuParam::m (slot yang sama dgn momentum Adam), GpuParam::akum dibiarkan nol ->
// berkas state & gpu_reset_optimizer_state tak perlu diubah. Koreksi bias Adam tidak berlaku untuk Muon.
//
// KERNEL (dirancang bersama algoritmanya): matmul Newton-Schulz sendiri, gk_ns_mm (tensor core FP16 wmma, akumulasi FP32).
// Aman karena U dinormalisasi lebih dulu: |elemen| <= 1, nilai singular <= 1 -> semua operand NS (X, A = X X^T,
// B = bA + cA^2) berorde 1, jauh di dalam jangkauan FP16. Matriks dikelompokkan per bentuk (m x n, m <= n; yang lebih
// tinggi daripada lebar ditranspos saat disalin ke ruang kerja) -> satu matmul ber-batch per kelompok.
// Di L4 d356: 16 matriks 356x356 (W_q/W_k/W_v/W_o x 4 blok) + 8 matriks 356x1424 (W_ff1, W_ff2^T).
//
// OPTIMASI 1 Jan 2027 (algoritma TIDAK berubah; versi 31 Des: 10,8 ms/langkah -> kini ~5,5 ms; r bench 1,49 -> 1,245 di
// sesi yang sama, tambahan biaya Muon tinggal 46%; galat lawan rujukan CPU double 1,55e-3 -> 1,35e-3):
//  (1) normalisasi: sqrt & bagi double dihitung SEKALI per matriks (gk_muon_invnorm), elemen cukup dikali float -- dulu
//      tiap elemen membagi double (FP64 GPU ini 1/64 laju): 2,0 -> 0,2 ms;
//  (2) keadaan NS disalin FP16 (Xh/Yh, A, B) -> operand matmul dibaca 2 byte, bukan float yg dikonversi tiap muat. Kernel lama
//      pun sudah membulatkan operand ke FP16; suku linear a X (a = 3,44, dominan) TETAP dari X float (Xf/Yf);
//  (3) epilog di dalam matmul: B = c AA + b A dan Y = B X + a X -> kernel gabung/salin & baca-tulis akumulasi hilang;
//      D (A atau X) dibaca sekaligus per baris fragmen (dulu satu putaran baca global per fragmen -> latensi tak tertutup);
//  (4) simetri: X X^T dan A A simetris -> hanya ubin segitiga atas dihitung, lalu dicerminkan (tanpa split-K);
//  (5) W_ff2 (ber-transpos) disalin/diterapkan per ubin 32x32 lewat shared -> baca & tulis menyatu;
//  (6) ekor K (356 = 11 x 32 + 4) melewati sub-langkah kosong; penyangga shared ganda (satu __syncthreads per langkah).
// Langkah training kita TERIKAT DAYA (80 W, klok 1,2-1,3 GHz): yang menolong = kurangi kerja & lalu lintas memori.
// Dua aliran (kelompok bersamaan) dan pipa per kelompok DIUKUR & DITOLAK: dua aliran 1,287 lawan satu aliran 1,245 (6/6
// putaran), pipa per kelompok seri -- di bawah batas daya tumpang-tindih tak mengurangi energi.
// ============================================================================
#pragma once
#include <vector>
#include <iostream>
#include <cmath>
#include <type_traits>
#include <mma.h>
#include <cuda_fp16.h>

// Bendera se-proses gk_muon dideklarasikan di gpu_transformer.cuh (ada di semua build; Muon sendiri butuh p1+ & GK_MM_V3).
constexpr float GK_MUON_MU = 0.95f;
constexpr double GK_MUON_SKALA_RMS = 0.2;
constexpr int GK_MUON_ITER = 5;
constexpr float GK_NS_A = 3.4445f, GK_NS_B = -4.7750f, GK_NS_C = 2.0315f;
constexpr int GK_MUON_POTONG = 4096;

// Satu matriks logis r x c = nb potongan kolom bersebelahan secara logis, tiap potongan r x cb baris-mayor di memorinya
// sendiri (W_q utuh = [W_q head0 | head1 | ...]; matriks biasa nb = 1).
struct GkMatMuon {
    int r, c, cb, nb;
    int trans;          // 1: ruang kerja menyimpan transposnya (c x r) supaya baris <= kolom
    long long off;      // offset di ruang kerja (float)
    int ptr0;           // indeks awal nb entri di tabel penunjuk w / g / m
    float skala;        // 0,2 sqrt(max(r,c))
};
struct GkMuonGrup { int m, n, z, k0; long long off; __half *A = nullptr, *B = nullptr; };
struct GkMuonRuang {
    int n_blok = -1;
    std::vector<GkMatMuon> mat;
    std::vector<GkMuonGrup> grup;
    GkMatMuon* d_mat = nullptr;
    float** d_w = nullptr; const float** d_g = nullptr; float** d_m = nullptr;
    int2* d_potong = nullptr; int n_potong = 0;     // matriks tanpa transpos: potongan linear GK_MUON_POTONG elemen
    int2* d_ubin = nullptr; int n_ubin = 0;         // matriks ber-transpos (W_ff2): ubin 32x32 (k, indeks ubin)
    float *X = nullptr, *Y = nullptr;      // keadaan NS float (X = keluaran tahap siap, lalu dinormalisasi di tempat)
    __half *Xh = nullptr, *Yh = nullptr;   // salinan FP16 (operand matmul)
    double* d_sumsq = nullptr; float* d_inv = nullptr;
    long long total = 0;
};
inline GkMuonRuang& gk_muon_ruang() { static GkMuonRuang r; return r; }

// Alamat sumber elemen (i, j) matriks logis: potongan j / cb, offset i*cb + j%cb di dalamnya.
__device__ __forceinline__ void gk_muon_cari(const GkMatMuon& M, int e, int& blk, int& off, long long& ruang) {
    const int i = e / M.c, j = e % M.c;
    blk = j / M.cb; off = i * M.cb + (j - blk * M.cb);
    ruang = M.off + (M.trans ? (long long)j * M.r + i : (long long)e);
}

// Tahap 1: momentum + Nesterov -> ruang kerja, sekaligus jumlah kuadrat per matriks.
__global__ void gk_muon_siap(const GkMatMuon* __restrict__ mat, const int2* __restrict__ potong, const float* const* gp,
                             float* const* mp, float* __restrict__ X, double* __restrict__ sumsq, float skala,
                             const float* __restrict__ klip) {
    __shared__ double sh[256];
    const int2 pc = potong[blockIdx.x];
    const GkMatMuon M = mat[pc.x];
    const float fg = klip ? skala * *klip : skala;
    const int akhir = min(M.r * M.c, pc.y + GK_MUON_POTONG);
    double a = 0.0;
    for (int e = pc.y + threadIdx.x; e < akhir; e += blockDim.x) {
        int blk, off; long long ru;
        gk_muon_cari(M, e, blk, off, ru);
        const float g = gp[M.ptr0 + blk][off] * fg;
        float* mm = mp[M.ptr0 + blk] + off;
        const float mb = GK_MUON_MU * *mm + g;
        *mm = mb;
        const float u = g + GK_MUON_MU * mb;
        X[ru] = u;
        a += (double)u * u;
    }
    sh[threadIdx.x] = a;
    __syncthreads();
    for (int l = 128; l > 0; l >>= 1) { if (threadIdx.x < l) sh[threadIdx.x] += sh[threadIdx.x + l]; __syncthreads(); }
    if (threadIdx.x == 0) atomicAdd(&sumsq[pc.x], sh[0]);
}
// Tahap 2: normalisasi Frobenius per matriks: kebalikan norma (double, sekali per matriks), lalu kali float per elemen
// (kelompok: z matriks m x n bersebelahan mulai k0).
__global__ void gk_muon_invnorm(const double* __restrict__ sumsq, float* __restrict__ inv, int n) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) inv[k] = (float)(1.0 / (sqrt(sumsq[k]) + 1e-7));
}
__global__ void gk_muon_normal(float* __restrict__ X, __half* __restrict__ Xh, const float* __restrict__ inv, int mn, int z, int k0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mn * z) return;
    const float v = X[i] * inv[k0 + i / mn];
    X[i] = v; Xh[i] = __float2half_rn(v);
}
// Tahap 4: W <- W - lr (skala O + wd W).
__global__ void gk_muon_terap(const GkMatMuon* __restrict__ mat, const int2* __restrict__ potong, float* const* wp,
                              const float* __restrict__ O, float lr, float wd) {
    const int2 pc = potong[blockIdx.x];
    const GkMatMuon M = mat[pc.x];
    const int akhir = min(M.r * M.c, pc.y + GK_MUON_POTONG);
    for (int e = pc.y + threadIdx.x; e < akhir; e += blockDim.x) {
        int blk, off; long long ru;
        gk_muon_cari(M, e, blk, off, ru);
        float* w = wp[M.ptr0 + blk] + off;
        *w -= lr * (M.skala * O[ru] + wd * *w);
    }
}
// Matriks ber-transpos (ruang kerja = transpos): ubin 32x32 lewat shared -> baca DAN tulis menyatu (dulu tulis/baca
// ber-stride r = 1424 per thread, ~8x lalu lintas utk sepertiga elemen). Matriks ini selalu nb = 1 (blk 0, off = e).
__global__ void gk_muon_siap_ubin(const GkMatMuon* __restrict__ mat, const int2* __restrict__ ubin, const float* const* gp,
                                  float* const* mp, float* __restrict__ X, double* __restrict__ sumsq, float skala,
                                  const float* __restrict__ klip) {
    __shared__ float t[32][33];
    __shared__ double sh[256];
    const int2 pc = ubin[blockIdx.x];
    const GkMatMuon M = mat[pc.x];
    const int ntj = (M.c + 31) / 32, i0 = (pc.y / ntj) * 32, j0 = (pc.y % ntj) * 32, tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
    const float fg = klip ? skala * *klip : skala;
    const float* g = gp[M.ptr0]; float* mm = mp[M.ptr0];
    double a = 0.0;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int i = i0 + ty + 8 * s, j = j0 + tx;
        if (i < M.r && j < M.c) {
            const size_t e = (size_t)i * M.c + j;
            const float gg = g[e] * fg;
            const float mb = GK_MUON_MU * mm[e] + gg;
            mm[e] = mb;
            const float u = gg + GK_MUON_MU * mb;
            t[ty + 8 * s][tx] = u;
            a += (double)u * u;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int i = i0 + tx, j = j0 + ty + 8 * s;
        if (i < M.r && j < M.c) X[M.off + (long long)j * M.r + i] = t[tx][ty + 8 * s];
    }
    sh[threadIdx.x] = a;
    __syncthreads();
    for (int l = 128; l > 0; l >>= 1) { if (threadIdx.x < l) sh[threadIdx.x] += sh[threadIdx.x + l]; __syncthreads(); }
    if (threadIdx.x == 0) atomicAdd(&sumsq[pc.x], sh[0]);
}
__global__ void gk_muon_terap_ubin(const GkMatMuon* __restrict__ mat, const int2* __restrict__ ubin, float* const* wp,
                                   const float* __restrict__ O, float lr, float wd) {
    __shared__ float t[32][33];
    const int2 pc = ubin[blockIdx.x];
    const GkMatMuon M = mat[pc.x];
    const int ntj = (M.c + 31) / 32, i0 = (pc.y / ntj) * 32, j0 = (pc.y % ntj) * 32, tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int i = i0 + tx, j = j0 + ty + 8 * s;
        if (i < M.r && j < M.c) t[tx][ty + 8 * s] = O[M.off + (long long)j * M.r + i];
    }
    __syncthreads();
    float* w = wp[M.ptr0];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int i = i0 + ty + 8 * s, j = j0 + tx;
        if (i < M.r && j < M.c) { float* p = w + (size_t)i * M.c + j; *p -= lr * (M.skala * t[ty + 8 * s][tx] + wd * *p); }
    }
}

// Matmul Newton-Schulz FP16 (tensor core wmma 16x16x16, akumulasi FP32), operand & hasil FP16 di memori global:
//   C (m x n) = alfa * A (m x K, baris-mayor) * op(B) + beta * D      (D boleh nullptr; D & C ber-ld n)
//   XF = true: D float dan hasil ditulis DUA kali, float (Cf) & FP16 (C) -- untuk Y = B X + a X: suku linear a X (a = 3,44,
//   suku dominan) tetap dari X float spt kode awal; FP16 menyimpan X sbg operand matmul saja (galat matriks hampir
//   low-rank naik 6e-4 -> 4e-3 bila X disimpan FP16 saja).
//   BT = true: B disimpan n x K baris-mayor, op(B) = B^T (Gram X X^T); BT = false: B disimpan K x n baris-mayor.
//   sim (hanya m == n, hasil simetris): blok di bawah diagonal ubin keluar; blok di atasnya menulis C[i][j] DAN C[j][i].
// Ubin 128x128, 8 warp (2 x 4, tiap warp 64x32 = 4x2 fragmen), muat global 8 byte (4 half; K & n kelipatan 4),
// prefetch register satu langkah BK di depan.
template <int BK, bool BT, bool XF>
__global__ void __launch_bounds__(256, 2)   // 2 blok/SM (128 register); BK 64 / 1 blok per SM diukur lebih lambat
gk_ns_mm(const __half* __restrict__ A, const __half* __restrict__ B, __half* __restrict__ C, const void* __restrict__ Dv,
         float* __restrict__ Cf, long long sA, long long sB, long long sC, int m, int n, int K, float alfa, float beta, int sim) {
    using namespace nvcuda;
    if (sim && blockIdx.x < blockIdx.y) return;
    constexpr int BM = 128, BN = 128, NT = 256, PA = BK + 8;
    constexpr int CH = BM * BK / 4 / NT;                 // potongan 4-half per thread per operand
    constexpr int BR = BT ? BN : BK, BC = BT ? BK + 8 : BN + 8;
    // Dua tahap shared (penyangga ganda -> satu __syncthreads per langkah BK); ruang epilog Cw menumpang di atasnya.
    constexpr int UA = BM * PA, UB = BR * BC, UTAHAP = UA + UB;
    static_assert(2 * UTAHAP * 2 >= 8 * 256 * 4, "ruang epilog");
    __shared__ __align__(32) __half sm[2 * UTAHAP];
    float (*Cw)[256] = reinterpret_cast<float (*)[256]>(sm);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wr = warp >> 2, wc = warp & 3;
    const int ib = blockIdx.y * BM, jb = blockIdx.x * BN, z = blockIdx.z;
    const __half* Az = A + z * sA;
    const __half* Bz = B + z * sB;
    uint2 ra[CH], rb[CH];
    const uint2 nol = make_uint2(0u, 0u);
    auto muat = [&](int q0) {
        #pragma unroll
        for (int u = 0; u < CH; ++u) {
            const int t = tid + u * NT;
            { const int r = t / (BK / 4), c = (t % (BK / 4)) * 4;
              ra[u] = (ib + r < m && q0 + c < K) ? *reinterpret_cast<const uint2*>(Az + (size_t)(ib + r) * K + q0 + c) : nol; }
            if constexpr (BT) { const int r = t / (BK / 4), c = (t % (BK / 4)) * 4;
              rb[u] = (jb + r < n && q0 + c < K) ? *reinterpret_cast<const uint2*>(Bz + (size_t)(jb + r) * K + q0 + c) : nol; }
            else { const int q = t / (BN / 4), c = (t % (BN / 4)) * 4;
              rb[u] = (q0 + q < K && jb + c < n) ? *reinterpret_cast<const uint2*>(Bz + (size_t)(q0 + q) * n + jb + c) : nol; }
        }
    };
    auto simpan = [&](int tahap) {
        __half* As = sm + tahap * UTAHAP; __half* Bs = As + UA;
        #pragma unroll
        for (int u = 0; u < CH; ++u) {
            const int t = tid + u * NT;
            { const int r = t / (BK / 4), c = (t % (BK / 4)) * 4; *reinterpret_cast<uint2*>(As + r * PA + c) = ra[u]; }
            if constexpr (BT) { const int r = t / (BK / 4), c = (t % (BK / 4)) * 4; *reinterpret_cast<uint2*>(Bs + r * BC + c) = rb[u]; }
            else { const int q = t / (BN / 4), c = (t % (BN / 4)) * 4; *reinterpret_cast<uint2*>(Bs + q * BC + c) = rb[u]; }
        }
    };
    using TataB = typename std::conditional<BT, wmma::col_major, wmma::row_major>::type;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    muat(0); simpan(0);
    __syncthreads();
    int tahap = 0;
    for (int q0 = 0; q0 < K; q0 += BK, tahap ^= 1) {
        const bool lanjut = q0 + BK < K;
        if (lanjut) muat(q0 + BK);
        const __half* As = sm + tahap * UTAHAP; const __half* Bs = As + UA;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            if (q0 + kk >= K) break;   // ekor K (356 = 11 x 32 + 4): sub-langkah kosong dilewati (seragam se-blok)
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, TataB> fb[2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) wmma::load_matrix_sync(fa[i], As + (wr * 64 + i * 16) * PA + kk, PA);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                if constexpr (BT) wmma::load_matrix_sync(fb[j], Bs + (wc * 32 + j * 16) * BC + kk, BC);
                else wmma::load_matrix_sync(fb[j], Bs + kk * BC + wc * 32 + j * 16, BC);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        if (lanjut) simpan(tahap ^ 1);   // tahap lain: semua thread sudah selesai membacanya sebelum __syncthreads lalu
        __syncthreads();
    }
    __half* Cz = C + z * sC;
    using TD = typename std::conditional<XF, float, __half>::type;
    const TD* Dz = Dv ? reinterpret_cast<const TD*>(Dv) + z * sC : nullptr;
    float* Cfz = XF ? Cf + z * sC : nullptr;
    auto ambil = [](const TD& x) -> float { if constexpr (XF) return x; else return __half2float(x); };
    const bool cermin = sim && blockIdx.x != blockIdx.y;
    float* cw = Cw[warp];
    // D dibaca DULU untuk satu baris fragmen (2 fragmen + cerminnya) sekaligus ke register: epilog lama menunggu satu putaran
    // baca global per fragmen (8-16 putaran berurutan, semua warp tiba bersamaan -> latensi tak tertutup; g2 BX 0,22 -> 0,35 ms).
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float dv[2][8], dm[2][8];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int e = lane + 32 * t;
                { const int ii = ib + wr * 64 + i * 16 + (e >> 4), jj = jb + wc * 32 + j * 16 + (e & 15);
                  dv[j][t] = (Dz && ii < m && jj < n) ? ambil(Dz[(size_t)ii * n + jj]) : 0.f; }
                { const int ii = ib + wr * 64 + i * 16 + (e & 15), jj = jb + wc * 32 + j * 16 + (e >> 4);
                  dm[j][t] = (Dz && cermin && ii < m && jj < n) ? ambil(Dz[(size_t)jj * n + ii]) : 0.f; }
            }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(cw, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int e = lane + 32 * t;
                const int ii = ib + wr * 64 + i * 16 + (e >> 4), jj = jb + wc * 32 + j * 16 + (e & 15);
                if (ii < m && jj < n) {
                    const size_t o = (size_t)ii * n + jj;
                    const float v = alfa * cw[e] + beta * dv[j][t];
                    Cz[o] = __float2half_rn(v);
                    if constexpr (XF) Cfz[o] = v;
                }
            }
            if (cermin) {   // lane berurutan -> ii berurutan -> tulis C[jj][ii] menyatu
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int e = lane + 32 * t, r = e & 15, k = e >> 4;
                    const int ii = ib + wr * 64 + i * 16 + r, jj = jb + wc * 32 + j * 16 + k;
                    if (ii < m && jj < n) {
                        const size_t o = (size_t)jj * n + ii;
                        const float v = alfa * cw[r * 16 + k] + beta * dm[j][t];
                        Cz[o] = __float2half_rn(v);
                        if constexpr (XF) Cfz[o] = v;
                    }
                }
            }
            __syncwarp();
        }
    }
}
constexpr int GK_NS_BK = 32;
template <bool BT, bool XF = false>
inline void gk_ns_mm_luncur(const __half* A, const __half* B, __half* C, const void* D, float* Cf, long long sA, long long sB,
                            long long sC, int m, int n, int K, int z, float alfa, float beta, bool sim) {
    dim3 grid((n + 127) / 128, (m + 127) / 128, z);
    gk_ns_mm<GK_NS_BK, BT, XF><<<grid, 256>>>(A, B, C, D, Cf, sA, sB, sC, m, n, K, alfa, beta, sim ? 1 : 0);
}
// Newton-Schulz kuintik pada satu kelompok; masukan X (float Xf + salinan FP16 Xh, sudah dinormalisasi). Keluaran float
// di Xf atau Yf (dikembalikan; jumlah iterasi sama di semua kelompok -> semua di buffer yang sama).
inline float* gk_muon_ns(GkMuonGrup& g, float* Xf, __half* Xh, float* Yf, __half* Yh) {
    const int m = g.m, n = g.n;
    const long long mn = (long long)m * n, mm = (long long)m * m;
    for (int it = 0; it < GK_MUON_ITER; ++it) {
        gk_ns_mm_luncur<true >(Xh, Xh, g.A, nullptr, nullptr, mn, mn, mm, m, m, n, g.z, 1.f, 0.f, true);        // A = X X^T
        gk_ns_mm_luncur<false>(g.A, g.A, g.B, g.A, nullptr, mm, mm, mm, m, m, m, g.z, GK_NS_C, GK_NS_B, true); // B = c A A + b A
        gk_ns_mm_luncur<false, true>(g.B, Xh, Yh, Xf, Yf, mm, mn, mn, m, n, m, g.z, 1.f, GK_NS_A, false);      // Y = B X + a X
        std::swap(Xf, Yf); std::swap(Xh, Yh);
    }
    return Xf;
}

// Bangun daftar matriks Muon, kelompok, tabel penunjuk & ruang kerja (sekali; ulang bila jumlah blok berubah).
inline void gk_muon_siapkan(GpuModel& md) {
    GkMuonRuang& R = gk_muon_ruang();
    std::vector<GkMatMuon> mat;
    std::vector<float*> hw, hm; std::vector<const float*> hg;
    auto tambah = [&](int r, int c, int cb, const std::vector<GpuParam*>& ps) {
        GkMatMuon M{r, c, cb, (int)ps.size(), r > c ? 1 : 0, 0, (int)hw.size(),
                    (float)(GK_MUON_SKALA_RMS * std::sqrt((double)std::max(r, c)))};
        for (auto* p : ps) { hw.push_back(p->val); hg.push_back(p->grad); hm.push_back(p->m); }
        mat.push_back(M);
    };
    for (auto& b : md.blocks) {
        for (auto* W : {&b.Wq, &b.Wk, &b.Wv}) {
            std::vector<GpuParam*> ps; for (auto& p : *W) ps.push_back(&p);
            tambah(b.d_model, b.d_head * (int)ps.size(), b.d_head, ps);
        }
        tambah(b.d_model, b.d_model, b.d_model, {&b.Wo});
        tambah(b.d_model, b.lebar1, b.lebar1, {&b.Wff1});
        tambah(b.d_ff, b.d_model, b.d_model, {&b.Wff2});
    }
    // Kelompokkan per bentuk ruang kerja (m x n, m <= n), urutan kemunculan pertama.
    std::vector<GkMatMuon> urut; std::vector<GkMuonGrup> grup;
    std::vector<bool> pakai(mat.size(), false);
    long long off = 0;
    for (size_t i = 0; i < mat.size(); ++i) {
        if (pakai[i]) continue;
        const int m = std::min(mat[i].r, mat[i].c), n = std::max(mat[i].r, mat[i].c);
        GkMuonGrup g{m, n, 0, (int)urut.size(), off};
        for (size_t j = i; j < mat.size(); ++j) {
            if (pakai[j] || std::min(mat[j].r, mat[j].c) != m || std::max(mat[j].r, mat[j].c) != n) continue;
            pakai[j] = true; GkMatMuon M = mat[j]; M.off = off; off += (long long)m * n; urut.push_back(M); ++g.z;
        }
        grup.push_back(g);
    }
    std::vector<int2> pot, ubn;
    for (int k = 0; k < (int)urut.size(); ++k) {
        if (urut[k].trans) {
            if (urut[k].nb != 1) { std::cerr << "!! Muon: matriks ber-transpos harus satu potongan\n"; std::exit(1); }
            const int nu = ((urut[k].r + 31) / 32) * ((urut[k].c + 31) / 32);
            for (int u = 0; u < nu; ++u) ubn.push_back(make_int2(k, u));
        } else
            for (int a = 0; a < urut[k].r * urut[k].c; a += GK_MUON_POTONG) pot.push_back(make_int2(k, a));
    }
    if (R.d_mat) {   // bangun ulang (growing): bebaskan yang lama
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(R.d_mat); cudaFree(R.d_w); cudaFree(R.d_g); cudaFree(R.d_m); cudaFree(R.d_potong); if (R.d_ubin) cudaFree(R.d_ubin);
        cudaFree(R.X); cudaFree(R.Y); cudaFree(R.Xh); cudaFree(R.Yh); cudaFree(R.d_sumsq); cudaFree(R.d_inv);
        for (auto& g : R.grup) { cudaFree(g.A); cudaFree(g.B); }
    }
    for (auto& g : grup) {
        CUDA_CHECK(cudaMalloc(&g.A, sizeof(__half) * g.m * g.m * g.z)); CUDA_CHECK(cudaMalloc(&g.B, sizeof(__half) * g.m * g.m * g.z));
    }
    CUDA_CHECK(cudaMalloc(&R.d_mat, sizeof(GkMatMuon) * urut.size()));
    CUDA_CHECK(cudaMalloc(&R.d_w, sizeof(float*) * hw.size()));
    CUDA_CHECK(cudaMalloc(&R.d_g, sizeof(float*) * hg.size()));
    CUDA_CHECK(cudaMalloc(&R.d_m, sizeof(float*) * hm.size()));
    CUDA_CHECK(cudaMalloc(&R.d_potong, sizeof(int2) * std::max<size_t>(1, pot.size())));
    CUDA_CHECK(cudaMalloc(&R.d_ubin, sizeof(int2) * std::max<size_t>(1, ubn.size())));
    CUDA_CHECK(cudaMalloc(&R.X, sizeof(float) * off)); CUDA_CHECK(cudaMalloc(&R.Y, sizeof(float) * off));
    CUDA_CHECK(cudaMalloc(&R.Xh, sizeof(__half) * off)); CUDA_CHECK(cudaMalloc(&R.Yh, sizeof(__half) * off));
    CUDA_CHECK(cudaMalloc(&R.d_sumsq, sizeof(double) * urut.size())); CUDA_CHECK(cudaMalloc(&R.d_inv, sizeof(float) * urut.size()));
    CUDA_CHECK(cudaMemcpy(R.d_mat, urut.data(), sizeof(GkMatMuon) * urut.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(R.d_w, hw.data(), sizeof(float*) * hw.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(R.d_g, hg.data(), sizeof(float*) * hg.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(R.d_m, hm.data(), sizeof(float*) * hm.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(R.d_potong, pot.data(), sizeof(int2) * pot.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(R.d_ubin, ubn.data(), sizeof(int2) * ubn.size(), cudaMemcpyHostToDevice));
    R.mat = urut; R.grup = grup; R.n_potong = (int)pot.size(); R.n_ubin = (int)ubn.size(); R.total = off; R.n_blok = (int)md.blocks.size();
}

// Satu langkah Muon untuk semua matriks blok. skala x *klip (nullptr = 1) = faktor gradien tertunda (sama dgn Adam K4).
inline void gk_muon_langkah(GpuModel& md, double lr, double wd, double skala, const float* klip) {
    GkMuonRuang& R = gk_muon_ruang();
    if (R.n_blok != (int)md.blocks.size()) gk_muon_siapkan(md);
    CUDA_CHECK(cudaMemsetAsync(R.d_sumsq, 0, sizeof(double) * R.mat.size()));
    if (R.n_potong) gk_muon_siap<<<R.n_potong, 256>>>(R.d_mat, R.d_potong, R.d_g, R.d_m, R.X, R.d_sumsq, (float)skala, klip);
    if (R.n_ubin) gk_muon_siap_ubin<<<R.n_ubin, 256>>>(R.d_mat, R.d_ubin, R.d_g, R.d_m, R.X, R.d_sumsq, (float)skala, klip);
    gk_muon_invnorm<<<((int)R.mat.size() + 63) / 64, 64>>>(R.d_sumsq, R.d_inv, (int)R.mat.size());
    const float* O = nullptr;
    for (auto& g : R.grup) {
        const int mn = g.m * g.n;
        gk_muon_normal<<<(unsigned)((mn * g.z + 255) / 256), 256>>>(R.X + g.off, R.Xh + g.off, R.d_inv, mn, g.z, g.k0);
        float* h = gk_muon_ns(g, R.X + g.off, R.Xh + g.off, R.Y + g.off, R.Yh + g.off);
        O = (h == R.X + g.off) ? R.X : R.Y;   // iterasi sama di semua kelompok -> semua hasil di buffer yang sama
    }
    if (R.n_potong) gk_muon_terap<<<R.n_potong, 256>>>(R.d_mat, R.d_potong, R.d_w, O, (float)lr, (float)wd);
    if (R.n_ubin) gk_muon_terap_ubin<<<R.n_ubin, 256>>>(R.d_mat, R.d_ubin, R.d_w, O, (float)lr, (float)wd);
}
