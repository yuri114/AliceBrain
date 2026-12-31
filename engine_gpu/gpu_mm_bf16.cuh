// MATMUL BF16 TENSOR CORE (25 Des 2026, -DGK_MM_BF16, PROTOTIPE / CALON -- MENGUBAH NUMERIK, wajib run validasi penuh).
// Pengganti konfigurasi k1 (m >= 128): operand float dibaca dari memori, DIBULATKAN ke bf16 saat ditulis ke shared, dikalikan
// dgn wmma 16x16x16 (akumulasi FP32). Split-K & parsial double & epilog sama dgn v2/v3 (S dari pemanggil), tapi pembagian K
// memakai kelipatan BK = 32. Ukur dulu (cuBLAS di bentuk L4 d356: BF16 2,2-2,9x FP32), putuskan kemudian.
// Ubin 128x128, 8 warp (2 baris x 4 kolom), tiap warp 64x32 = 4x2 fragmen. Epilog lewat ruang shared per warp 16x16.
// 31 Des 2026 (A5 Muon): kernel dijadikan templat tipe elemen E. E = __half (FP16, tensor core sejak sm_70 -> jalan di build
// bawaan sm_75) SELALU tersedia di build GK_MM_V3 dan dipakai HANYA oleh Newton-Schulz Muon (engine_gpu/gpu_muon.cuh), yang
// operandnya sudah dinormalisasi (|x| <= ~1, jadi jangkauan FP16 cukup & mantisanya 3 bit lebih teliti dari bf16).
// E = __nv_bfloat16 hanya dgn -DGK_MM_BF16 (butuh sm_80). Matmul model TIDAK berubah: jalur bf16 tetap di balik GK_MM_BF16.
#pragma once
#ifdef GK_MM_V3
#include <mma.h>
#include <cuda_fp16.h>
#ifdef GK_MM_BF16
#include <cuda_bf16.h>
#endif
template <typename E> __device__ __forceinline__ E gk_ke_e(float v);
template <> __device__ __forceinline__ __half gk_ke_e<__half>(float v) { return __float2half_rn(v); }
#ifdef GK_MM_BF16
template <> __device__ __forceinline__ __nv_bfloat16 gk_ke_e<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
#endif

template <typename E, int VA, int VB>
__global__ void __launch_bounds__(256)
gk_mm_tc(const float* __restrict__ a, int sa_i, int sa_q, long long strideA,
           const float* __restrict__ b, int sb_q, int sb_j, long long strideB,
           float* __restrict__ c, gk_parsial_t* __restrict__ parsial, long long strideC,
           int m, int n, int K, int S, bool akumulasi, int segL, long long segA, long long segB) {
    using namespace nvcuda;
    constexpr int BM = 128, BN = 128, BK = 32, NT = 256, LDA = BK + 8, LDB = BN + 8;
    __shared__ __align__(32) E As[BM][LDA];
    __shared__ __align__(32) E Bs[BK][LDB];
    __shared__ __align__(32) float Cw[8][16 * 16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wr = warp >> 2, wc = warp & 3;
    const int ib = blockIdx.y * BM, jb = blockIdx.x * BN;
    const int z = blockIdx.z / S, s = blockIdx.z % S;
    const int per = (((K + S - 1) / S) + BK - 1) / BK * BK;
    const int q_awal = min(K, s * per), q_akhir = min(K, q_awal + per);
    const float* A = a + z * strideA;
    const float* B = b + z * strideB;
    float ra[16], rb[16];   // 128x32 / 256 thread = 16 float per operand

    auto muat = [&](int q0) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = tid + u * NT;
            if constexpr (VA == 1) {
                const int r = t >> 3, q4 = (t & 7) * 4;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (ib + r < m && q0 + q4 < q_akhir) v = *reinterpret_cast<const float4*>(A + (size_t)(ib + r) * sa_i + q0 + q4);
                ra[4 * u] = v.x; ra[4 * u + 1] = v.y; ra[4 * u + 2] = v.z; ra[4 * u + 3] = v.w;
            } else if constexpr (VA == 2) {
                const int q = t >> 5, r4 = (t & 31) * 4;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (ib + r4 < m && q0 + q < q_akhir) v = *reinterpret_cast<const float4*>(A + (size_t)(q0 + q) * sa_q + ib + r4);
                ra[4 * u] = v.x; ra[4 * u + 1] = v.y; ra[4 * u + 2] = v.z; ra[4 * u + 3] = v.w;
            }
            if constexpr (VB == 2) {
                const int q = t >> 5, j4 = (t & 31) * 4;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (jb + j4 < n && q0 + q < q_akhir) v = *reinterpret_cast<const float4*>(B + (size_t)(q0 + q) * sb_q + jb + j4);
                rb[4 * u] = v.x; rb[4 * u + 1] = v.y; rb[4 * u + 2] = v.z; rb[4 * u + 3] = v.w;
            } else if constexpr (VB == 1) {
                const int j = t >> 3, q4 = (t & 7) * 4;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (jb + j < n && q0 + q4 < q_akhir) v = *reinterpret_cast<const float4*>(B + q0 + q4 + (size_t)(jb + j) * sb_j);
                rb[4 * u] = v.x; rb[4 * u + 1] = v.y; rb[4 * u + 2] = v.z; rb[4 * u + 3] = v.w;
            }
        }
        if constexpr (VA == 0) {
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                const int t = tid + u * NT; int r, q;
                if (sa_q == 1) { r = t / BK; q = t % BK; } else { q = t / BM; r = t % BM; }
                ra[u] = (ib + r < m && q0 + q < q_akhir) ? A[(size_t)(ib + r) * sa_i + gk_off_q(q0 + q, sa_q, segL, segA)] : 0.f;
            }
        }
        if constexpr (VB == 0) {
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                const int t = tid + u * NT; int r, q;
                if (sb_j == 1) { q = t / BN; r = t % BN; } else { r = t / BK; q = t % BK; }
                rb[u] = (jb + r < n && q0 + q < q_akhir) ? B[gk_off_q(q0 + q, sb_q, segL, segB) + (size_t)(jb + r) * sb_j] : 0.f;
            }
        }
    };
    auto simpan = [&]() {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = tid + u * NT;
            if constexpr (VA == 1) { const int r = t >> 3, q4 = (t & 7) * 4;
                #pragma unroll
                for (int k = 0; k < 4; ++k) As[r][q4 + k] = gk_ke_e<E>(ra[4 * u + k]); }
            else if constexpr (VA == 2) { const int q = t >> 5, r4 = (t & 31) * 4;
                #pragma unroll
                for (int k = 0; k < 4; ++k) As[r4 + k][q] = gk_ke_e<E>(ra[4 * u + k]); }
            if constexpr (VB == 2) { const int q = t >> 5, j4 = (t & 31) * 4;
                #pragma unroll
                for (int k = 0; k < 4; ++k) Bs[q][j4 + k] = gk_ke_e<E>(rb[4 * u + k]); }
            else if constexpr (VB == 1) { const int j = t >> 3, q4 = (t & 7) * 4;
                #pragma unroll
                for (int k = 0; k < 4; ++k) Bs[q4 + k][j] = gk_ke_e<E>(rb[4 * u + k]); }
        }
        if constexpr (VA == 0) {
            #pragma unroll
            for (int u = 0; u < 16; ++u) { const int t = tid + u * NT; int r, q;
                if (sa_q == 1) { r = t / BK; q = t % BK; } else { q = t / BM; r = t % BM; }
                As[r][q] = gk_ke_e<E>(ra[u]); }
        }
        if constexpr (VB == 0) {
            #pragma unroll
            for (int u = 0; u < 16; ++u) { const int t = tid + u * NT; int r, q;
                if (sb_j == 1) { q = t / BN; r = t % BN; } else { r = t / BK; q = t % BK; }
                Bs[q][r] = gk_ke_e<E>(rb[u]); }
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);

    if (q_awal < q_akhir) { muat(q_awal); simpan(); }
    __syncthreads();
    for (int q0 = q_awal; q0 < q_akhir; q0 += BK) {
        const bool lanjut = q0 + BK < q_akhir;
        if (lanjut) muat(q0 + BK);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, E, wmma::row_major> fa[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, E, wmma::row_major> fb[2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) wmma::load_matrix_sync(fa[i], &As[wr * 64 + i * 16][kk], LDA);
            #pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], &Bs[kk][wc * 32 + j * 16], LDB);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
        if (lanjut) simpan();
        __syncthreads();
    }
    float* cw = Cw[warp];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(cw, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int e = lane; e < 256; e += 32) {
                const int ii = ib + wr * 64 + i * 16 + (e >> 4), jj = jb + wc * 32 + j * 16 + (e & 15);
                if (ii < m && jj < n) {
                    const float v = cw[e];
                    if (S > 1) parsial[((size_t)blockIdx.z) * m * n + (size_t)ii * n + jj] = (gk_parsial_t)v;
                    else { float* C = c + z * strideC + (size_t)ii * n + jj; if (akumulasi) *C += v; else *C = v; }
                }
            }
            __syncwarp();
        }
}

template <typename E>
inline void gk_mm_tc_luncur(const float* a, int sa_i, int sa_q, long long strideA,
                            const float* b, int sb_q, int sb_j, long long strideB,
                            float* c, gk_parsial_t* parsial, long long strideC, int m, int n, int K, int batch, int S,
                            bool akumulasi, int segL, long long segA, long long segB, cudaStream_t aliran) {
    const int va = gk_v3_jalur(a, sa_i, sa_q, strideA, m, K, segL);
    const int vb = gk_v3_jalur(b, sb_j, sb_q, strideB, n, K, segL);
    dim3 grid((n + 127) / 128, (m + 127) / 128, batch * S);
#define GK_B16(VA_, VB_) gk_mm_tc<E, VA_, VB_><<<grid, 256, 0, aliran>>>(a, sa_i, sa_q, strideA, b, sb_q, sb_j, strideB, c, parsial, \
                                                                       strideC, m, n, K, S, akumulasi, segL, segA, segB)
    switch (va * 3 + vb) {
        case 0: GK_B16(0, 0); break; case 1: GK_B16(0, 1); break; case 2: GK_B16(0, 2); break;
        case 3: GK_B16(1, 0); break; case 4: GK_B16(1, 1); break; case 5: GK_B16(1, 2); break;
        case 6: GK_B16(2, 0); break; case 7: GK_B16(2, 1); break; default: GK_B16(2, 2); break;
    }
#undef GK_B16
}
#ifdef GK_MM_BF16
// -DGK_MM_BF16_BLOK: kepala keluaran (proyeksi kosakata fwd/bwd) TETAP FP32 (v3); bf16 hanya di matmul blok.
inline int& gk_bf16_tahan() { static int v = 0; return v; }
struct GkBf16Tahan { GkBf16Tahan() { ++gk_bf16_tahan(); } ~GkBf16Tahan() { --gk_bf16_tahan(); } };
inline void gk_mm_bf16_luncur(const float* a, int sa_i, int sa_q, long long strideA,
                              const float* b, int sb_q, int sb_j, long long strideB,
                              float* c, gk_parsial_t* parsial, long long strideC, int m, int n, int K, int batch, int S,
                              bool akumulasi, int segL, long long segA, long long segB, cudaStream_t aliran) {
    gk_mm_tc_luncur<__nv_bfloat16>(a, sa_i, sa_q, strideA, b, sb_q, sb_j, strideB, c, parsial, strideC, m, n, K, batch, S,
                                   akumulasi, segL, segA, segB, aliran);
}
#endif
#endif
