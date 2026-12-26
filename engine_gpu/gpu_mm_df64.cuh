// Disertakan di AKHIR gpu_kernels.cuh (butuh GK_TS, GK_RB, CUDA_CHECK dari sana).
//
// ============================================================================
// MATMUL BLOK df64 UMUM (29 Sep 2026) -- pengganti gk_matmul_*_tiled (akumulator double).
//
// Kernel lama menyimpan operand float di shared memory sebagai DOUBLE dan menjumlah dalam
// double (warisan penolakan akumulator float 19 Agu, -5,3%) -- jadi ~46% waktu langkah batched
// adalah aritmetika FP64 (1/64 laju di RTX 3060). Di sini: perkalian dua float dibuat EKSAK
// (two-prod: p + fmaf(a,b,-p)), penjumlahan two-sum pasangan float (~48 bit) -- presisi setara
// akumulator double, jalan di unit FP32. Ditambah register blocking (GK_RB x GK_RB per thread).
//
// Satu kernel untuk semua bentuk lewat stride:
//   C(i,j) [=|+=] sum_q A(i,q) * B(q,j)
//   A(i,q) = a[z*strideA + i*sa_i + q*sa_q],  B(q,j) = b[z*strideB + q*sb_q + j*sb_j]
//   C(i,j) = c[z*strideC + i*n + j]           (z = indeks batch)
// Reduksi panjang dengan keluaran kecil (gradien bobot, mis. 116x29 dari 1024 baris) dipecah
// SPLIT-K ke buffer parsial double + reduksi berurutan -> tetap deterministik.
// ============================================================================
#pragma once
#include <algorithm>

__device__ __forceinline__ void df_fma_ff(float a, float b, float& s_hi, float& s_lo) {
    float p = a * b;
    float e = fmaf(a, b, -p);            // a*b = p + e EKSAK
    float t = s_hi + p;
    float bb = t - s_hi;
    float te = (s_hi - (t - bb)) + (p - bb);
    s_hi = t;
    s_lo += te + e;
}

// K BERSEGMEN (22 Des 2026, gabung Q/K/V): bila segL > 0, indeks reduksi q dibaca sebagai (segmen s = q / segL,
// p = q % segL) dan alamat operand = s*seg + p*stride_q (bukan q*stride_q). Dipakai utk dX = sum_head dC_h W_h^T
// dalam SATU matmul (K = jumlah segmen x segL). segL = 0 -> perilaku lama persis.
__device__ __forceinline__ long long gk_off_q(int q, int s_q, int segL, long long seg) {
    if (segL <= 0) return (long long)q * s_q;
    const int s = q / segL;
    return (long long)s * seg + (long long)(q - s * segL) * s_q;
}
template <int RBK>
__global__ void gk_mm_df64(const float* __restrict__ a, int sa_i, int sa_q, long long strideA,
                           const float* __restrict__ b, int sb_q, int sb_j, long long strideB,
                           float* __restrict__ c, double* __restrict__ parsial, long long strideC,
                           int m, int n, int K, int S, bool akumulasi,
                           int segL, long long segA, long long segB) {
    constexpr int UBK = GK_TS * RBK;
    __shared__ float As[GK_TS][UBK + 1];   // [q][i]
    __shared__ float Bs[GK_TS][UBK + 1];   // [q][j]
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * GK_TS + tx;
    const int ib = blockIdx.y * UBK, jb = blockIdx.x * UBK;
    const int z = blockIdx.z / S, s = blockIdx.z % S;
    const int per = (K + S - 1) / S;
    const int q_awal = s * per, q_akhir = min(K, q_awal + per);
    const float* A = a + z * strideA;
    const float* B = b + z * strideB;
    float sh[RBK][RBK], sl[RBK][RBK];
    #pragma unroll
    for (int r = 0; r < RBK; ++r)
        #pragma unroll
        for (int t = 0; t < RBK; ++t) { sh[r][t] = 0.f; sl[r][t] = 0.f; }

    for (int q0 = q_awal; q0 < q_akhir; q0 += GK_TS) {
        // Muat ubin: dimensi ber-stride 1 dibuat tercepat supaya coalesced.
        for (int t = tid; t < UBK * GK_TS; t += GK_TS * GK_TS) {
            int r, q;
            if (sa_q == 1) { r = t / GK_TS; q = t % GK_TS; } else { q = t / UBK; r = t % UBK; }
            As[q][r] = (ib + r < m && q0 + q < q_akhir) ? A[(size_t)(ib + r) * sa_i + gk_off_q(q0 + q, sa_q, segL, segA)] : 0.f;
            if (sb_j == 1) { q = t / UBK; r = t % UBK; } else { r = t / GK_TS; q = t % GK_TS; }
            Bs[q][r] = (jb + r < n && q0 + q < q_akhir) ? B[gk_off_q(q0 + q, sb_q, segL, segB) + (size_t)(jb + r) * sb_j] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < GK_TS; ++q) {
            float av[RBK], bv[RBK];
            #pragma unroll
            for (int r = 0; r < RBK; ++r) { av[r] = As[q][ty + GK_TS * r]; bv[r] = Bs[q][tx + GK_TS * r]; }
            #pragma unroll
            for (int r = 0; r < RBK; ++r)
                #pragma unroll
#ifdef GK_MM_F32
                // UJI 22 Des 2026: akumulator FP32 biasa (satu FMA). Kepala keluaran (gpu_kepala_lebur.cuh) TIDAK ikut.
                for (int t = 0; t < RBK; ++t) sh[r][t] = fmaf(av[r], bv[t], sh[r][t]);
#else
                for (int t = 0; t < RBK; ++t) df_fma_ff(av[r], bv[t], sh[r][t], sl[r][t]);
#endif
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < RBK; ++r) {
        const int i = ib + ty + GK_TS * r;
        #pragma unroll
        for (int t = 0; t < RBK; ++t) {
            const int j = jb + tx + GK_TS * t;
            if (i < m && j < n) {
                if (S > 1) {
                    parsial[((size_t)blockIdx.z) * m * n + (size_t)i * n + j] = (double)sh[r][t] + (double)sl[r][t];
                } else {
                    float v = sh[r][t] + sl[r][t];
                    float* C = c + z * strideC + (size_t)i * n + j;
                    if (akumulasi) *C += v; else *C = v;
                }
            }
        }
    }
}
// P = double (df64, bawaan) atau float (GK_PARSIAL_F32: parsial kernel f32 = nilai acc float itu sendiri -> menyimpannya float
// tanpa kehilangan apa pun; reduksi tetap menjumlah dalam DOUBLE dgn urutan sama -> hasil identik bit).
template <typename P>
__global__ void gk_mm_reduksi_parsial(const P* __restrict__ parsial, float* __restrict__ c,
                                      long long strideC, int m, int n, int S, int batch, bool akumulasi) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long mn = (long long)m * n;
    if (idx >= mn * batch) return;
    int z = (int)(idx / mn); long long e = idx % mn;
    double acc = 0.0;
    for (int s = 0; s < S; ++s) acc += parsial[((size_t)z * S + s) * mn + e];
    float* C = c + z * strideC + e;
    if (akumulasi) *C += static_cast<float>(acc); else *C = static_cast<float>(acc);
}
// CABANG (25 Des 2026, -DGK_CABANG): dua matmul yg saling bebas (mis. dX & dW di backward) dijalankan BERSAMAAN -- yg kedua
// di aliran (stream) non-blocking kedua, dgn event pisah/gabung. Isi hitungan tak berubah sama sekali (kernel, S, urutan
// akumulasi sama); hanya penjadwalan. Tujuan: matmul blok L4 d356 cuma 48-72 blok utk ~60 slot SM -> gelombang kedua hampir
// kosong; dua matmul sekaligus mengisi celah itu. Tiap aliran punya ruang parsial split-K sendiri.
#ifdef GK_CABANG
inline cudaStream_t& gk_aliran() { static cudaStream_t s = 0; return s; }
struct GkCabang { cudaStream_t s = nullptr; cudaEvent_t pisah = nullptr, gabung = nullptr; };
inline GkCabang& gk_cabang() {
    static GkCabang c = [] { GkCabang x; CUDA_CHECK(cudaStreamCreateWithFlags(&x.s, cudaStreamNonBlocking));
                             CUDA_CHECK(cudaEventCreateWithFlags(&x.pisah, cudaEventDisableTiming));
                             CUDA_CHECK(cudaEventCreateWithFlags(&x.gabung, cudaEventDisableTiming)); return x; }();
    return c;
}
// Pakai: gk_cabang_mulai(); <matmul A di aliran 2>; gk_cabang_utama(); <matmul B di aliran utama>; gk_cabang_gabung();
inline void gk_cabang_mulai() { auto& c = gk_cabang(); CUDA_CHECK(cudaEventRecord(c.pisah, 0)); CUDA_CHECK(cudaStreamWaitEvent(c.s, c.pisah, 0)); gk_aliran() = c.s; }
inline void gk_cabang_utama() { gk_aliran() = 0; }
inline void gk_cabang_gabung() { auto& c = gk_cabang(); gk_aliran() = 0; CUDA_CHECK(cudaEventRecord(c.gabung, c.s)); CUDA_CHECK(cudaStreamWaitEvent(0, c.gabung, 0)); }
#define GK_ALIRAN gk_aliran()
#else
inline void gk_cabang_mulai() {}
inline void gk_cabang_utama() {}
inline void gk_cabang_gabung() {}
#define GK_ALIRAN 0
#endif
// Jumlah SM GPU aktif (26 Des 2026, paket 4): dibaca sekali saat program jalan. Heuristik split-K dulu menanam 30 SM
// (RTX 3060 Laptop); di GPU itu hasilnya tetap persis sama (2 x 30 = 60, 4 x 30 = 120), di GPU lain sasaran blok ikut menyesuaikan.
inline int gk_jumlah_sm() {
    static int v = [] { int dev = 0, n = 0; CUDA_CHECK(cudaGetDevice(&dev));
                        CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n > 0 ? n : 30; }();
    return v;
}
// Ruang kerja parsial split-K, tumbuh sesuai kebutuhan (tak pernah dibebaskan). Satu per aliran (GK_CABANG).
inline double* gk_ruang_parsial(size_t n_double) {
    static double* buf[2] = {nullptr, nullptr};
    static size_t kapasitas[2] = {0, 0};
    const int i = (GK_ALIRAN != 0) ? 1 : 0;
    if (n_double > kapasitas[i]) {
        if (buf[i]) { CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaFree(buf[i])); }
        CUDA_CHECK(cudaMalloc(&buf[i], sizeof(double) * n_double));
        kapasitas[i] = n_double;
    }
    return buf[i];
}
#if defined(GK_MM_F32) && defined(GK_MM_V2)
#include "gpu_mm_f32.cuh"   // kernel FP32 v2 (ubin besar + double buffering), 22 Des 2026
#endif
#ifdef GK_MM_CATAT
// 26 Des 2026 (paket 4, HANYA build alat sapu_mm.cu): catat argumen persis tiap panggilan matmul supaya bisa diputar ulang.
#include <vector>
struct GkPanggilMM { const float* a; int sa_i, sa_q; long long strideA; const float* b; int sb_q, sb_j; long long strideB;
                     float* c; long long strideC; int m, n, K, batch; bool akumulasi; int segL; long long segA, segB; };
inline std::vector<GkPanggilMM>& gk_catatan_mm() { static std::vector<GkPanggilMM> v; return v; }
inline bool& gk_catat_aktif() { static bool b = false; return b; }
#endif
inline void gpu_mm_df64(const float* a, int sa_i, int sa_q, long long strideA,
                        const float* b, int sb_q, int sb_j, long long strideB,
                        float* c, long long strideC, int m, int n, int K, int batch, bool akumulasi,
                        int segL = 0, long long segA = 0, long long segB = 0) {
#ifdef GK_PROFIL
    GK_JAM("mm " + std::to_string(m) + "x" + std::to_string(n) + " K" + std::to_string(K) + " z" + std::to_string(batch)
           + (sa_q == 1 ? " A" : " At") + (sb_j == 1 ? " B" : " Bt") + (segL > 0 ? " seg" : ""));
#endif
#ifdef GK_MM_CATAT
    if (gk_catat_aktif()) gk_catatan_mm().push_back({a, sa_i, sa_q, strideA, b, sb_q, sb_j, strideB, c, strideC, m, n, K, batch,
                                                     akumulasi, segL, segA, segB});
#endif
    int tk = -1;   // GK_MM_TABEL: konfig dari tabel (0 = paksa kernel lama di bawah), -1 = tak ada di tabel
    (void)tk;
#if defined(GK_MM_F32) && defined(GK_MM_V2) && defined(GK_MM_TABEL)
    {
        int tS = 1;
        if (gk_tabel_cari(m, n, K, batch, sa_q == 1, sb_j == 1, segL > 0, tk, tS) && tk > 0) {
            gk_mm_f32_v2_jalan(tk, a, sa_i, sa_q, strideA, b, sb_q, sb_j, strideB, c, strideC, m, n, K, batch, akumulasi,
                               segL, segA, segB, tS);
            return;
        }
    }
#endif
#if defined(GK_MM_F32) && defined(GK_MM_V2)
    if (tk != 0) {
        const int k = gk_pilih_konfig(m, n, K, batch);
        if (k > 0) { gpu_mm_f32_v2(k, a, sa_i, sa_q, strideA, b, sb_q, sb_j, strideB, c, strideC, m, n, K, batch, akumulasi,
                                   segL, segA, segB); return; }
    }
#endif
    dim3 block(GK_TS, GK_TS);
    const int SASARAN = 4 * gk_jumlah_sm();   // ~4 blok per SM (dulu tertanam 120 = 4 x 30 SM)
    const long long ubin4 = (long long)((m + 63) / 64) * ((n + 63) / 64) * batch;
    const bool pakai4 = ubin4 >= SASARAN / 2;
    const int ub = pakai4 ? GK_TS * GK_RB : GK_TS;
    const long long ubin = (long long)((m + ub - 1) / ub) * ((n + ub - 1) / ub) * batch;
    int S = 1;
    if (ubin < SASARAN && K >= 128) {
        S = (int)((SASARAN + ubin - 1) / ubin);
        S = std::min(S, K / 64);
        S = std::min(S, 32);
        if (S < 1) S = 1;
    }
    double* parsial = (S > 1) ? gk_ruang_parsial((size_t)S * m * n * batch) : nullptr;
    dim3 grid((n + ub - 1) / ub, (m + ub - 1) / ub, batch * S);
    if (pakai4) gk_mm_df64<GK_RB><<<grid, block, 0, GK_ALIRAN>>>(a, sa_i, sa_q, strideA, b, sb_q, sb_j, strideB, c, parsial, strideC, m, n, K, S, akumulasi, segL, segA, segB);
    else        gk_mm_df64<1><<<grid, block, 0, GK_ALIRAN>>>(a, sa_i, sa_q, strideA, b, sb_q, sb_j, strideB, c, parsial, strideC, m, n, K, S, akumulasi, segL, segA, segB);
    if (S > 1) {
        long long total = (long long)m * n * batch;
        gk_mm_reduksi_parsial<<<(unsigned)((total + 255) / 256), 256, 0, GK_ALIRAN>>>(parsial, c, strideC, m, n, S, batch, akumulasi);
    }
}
// Bentuk standar (baris-mayor), dipakai pembungkus gpu_matmul_forward/backward.
inline void gpu_mm_df64_forward(const float* a, const float* b, float* c, int m, int k, int n) {
    gpu_mm_df64(a, k, 1, 0, b, n, 1, 0, c, 0, m, n, k, 1, false);
}
inline void gpu_mm_df64_backward(const float* a, const float* b, const float* dc, float* da, float* db, int m, int k, int n) {
    // db[k x n] += a^T[k x m] * dc      (A(p, q=i) = a[i*k + p])     -- aliran 2 bila GK_CABANG
    gk_cabang_mulai();
    gpu_mm_df64(a, 1, k, 0, dc, n, 1, 0, db, 0, k, n, m, 1, true);
    gk_cabang_utama();
    // da[m x k] += dc[m x n] * b^T      (B(q=j, p) = b[p*n + j])
    gpu_mm_df64(dc, n, 1, 0, b, 1, n, 0, da, 0, m, k, n, 1, true);
    gk_cabang_gabung();
}
