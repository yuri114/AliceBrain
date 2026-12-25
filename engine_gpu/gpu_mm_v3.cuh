// MATMUL FP32 v3 (25 Des 2026, -DGK_MM_V3, di atas GK_MM_V2) -- pengganti konfigurasi k1 (ubin 128x128, BK 8, 8x8/thread).
// TUJUAN: lebih cepat TANPA mengubah satu bit pun hasil. Tiap elemen keluaran dihitung PERSIS seperti v2:
//   acc = +0; untuk q naik di [q_awal, q_akhir): acc = fmaf(a, b, acc)  -> pembagian split-K (S, per) sama, BK = 8 sama,
//   parsial double & reduksi berurutan sama, epilog (tulis / +=) sama. Yang berubah hanya CARA data dipindah:
//   - muat global float4 bila dimensi ber-stride 1 sejajar 16 byte (VA/VB = 1: sumbu K berurutan, 2: sumbu M/N berurutan),
//     jalur skalar v2 utk sisanya (d_head 89, K bersegmen);
//   - baca shared float4: thread memegang baris {4ty..4ty+3, 64+4ty..} & kolom {4tx.., 64+4tx..} -> 4 LDS.128 per q
//     (v2: 16 LDS.32). Penempatan baris/kolom per thread berbeda dari v2, tapi elemen tak saling bergantung.
// Bantalan +4 pada baris shared: tulis transpos (VA/VB = 1) bebas konflik bank 2-arah; float4 tetap sejajar (132*4 = 16*33).
#pragma once
#ifdef GK_MM_V3

template <int VA, int VB>
__global__ void __launch_bounds__(256, 2)
gk_mm_f32_v3(const float* __restrict__ a, int sa_i, int sa_q, long long strideA,
             const float* __restrict__ b, int sb_q, int sb_j, long long strideB,
             float* __restrict__ c, gk_parsial_t* __restrict__ parsial, long long strideC,
             int m, int n, int K, int S, bool akumulasi, int segL, long long segA, long long segB) {
    constexpr int BM = 128, BN = 128, BK = 8, NT = 256, LD = BM + 4;
    __shared__ __align__(16) float As[2][BK][LD];
    __shared__ __align__(16) float Bs[2][BK][LD];
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    const int ib = blockIdx.y * BM, jb = blockIdx.x * BN;
    const int z = blockIdx.z / S, s = blockIdx.z % S;
    const int per = (((K + S - 1) / S) + BK - 1) / BK * BK;          // = v2 (BK 8)
    const int q_awal = min(K, s * per), q_akhir = min(K, q_awal + per);
    const float* A = a + z * strideA;
    const float* B = b + z * strideB;

    // Register muat: jalur vektor 1 float4, jalur skalar 4 float (= LA/LB v2: 128*8/256).
    float ra[4], rb[4];
    auto muat = [&](int q0) {
        if constexpr (VA == 1) {          // A(i,q) = A[i*sa_i + q], sumbu q berurutan
            const int r = tid >> 1, q4 = (tid & 1) * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (ib + r < m && q0 + q4 < q_akhir) v = *reinterpret_cast<const float4*>(A + (size_t)(ib + r) * sa_i + q0 + q4);
            ra[0] = v.x; ra[1] = v.y; ra[2] = v.z; ra[3] = v.w;
        } else if constexpr (VA == 2) {   // A(i,q) = A[q*sa_q + i], sumbu i berurutan
            const int q = tid >> 5, r4 = (tid & 31) * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (ib + r4 < m && q0 + q < q_akhir) v = *reinterpret_cast<const float4*>(A + (size_t)(q0 + q) * sa_q + ib + r4);
            ra[0] = v.x; ra[1] = v.y; ra[2] = v.z; ra[3] = v.w;
        } else {                          // skalar, pemetaan v2
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int t = tid + u * NT; int r, q;
                if (sa_q == 1) { r = t / BK; q = t % BK; } else { q = t / BM; r = t % BM; }
                ra[u] = (ib + r < m && q0 + q < q_akhir) ? A[(size_t)(ib + r) * sa_i + gk_off_q(q0 + q, sa_q, segL, segA)] : 0.f;
            }
        }
        if constexpr (VB == 1) {          // B(q,j) = B[q + j*sb_j], sumbu q berurutan
            const int r = tid >> 1, q4 = (tid & 1) * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (jb + r < n && q0 + q4 < q_akhir) v = *reinterpret_cast<const float4*>(B + q0 + q4 + (size_t)(jb + r) * sb_j);
            rb[0] = v.x; rb[1] = v.y; rb[2] = v.z; rb[3] = v.w;
        } else if constexpr (VB == 2) {   // B(q,j) = B[q*sb_q + j], sumbu j berurutan
            const int q = tid >> 5, r4 = (tid & 31) * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (jb + r4 < n && q0 + q < q_akhir) v = *reinterpret_cast<const float4*>(B + (size_t)(q0 + q) * sb_q + jb + r4);
            rb[0] = v.x; rb[1] = v.y; rb[2] = v.z; rb[3] = v.w;
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int t = tid + u * NT; int r, q;
                if (sb_j == 1) { q = t / BN; r = t % BN; } else { r = t / BK; q = t % BK; }
                rb[u] = (jb + r < n && q0 + q < q_akhir) ? B[gk_off_q(q0 + q, sb_q, segL, segB) + (size_t)(jb + r) * sb_j] : 0.f;
            }
        }
    };
    auto simpan = [&](int bf) {
        if constexpr (VA == 1) {
            const int r = tid >> 1, q4 = (tid & 1) * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) As[bf][q4 + k][r] = ra[k];
        } else if constexpr (VA == 2) {
            const int q = tid >> 5, r4 = (tid & 31) * 4;
            *reinterpret_cast<float4*>(&As[bf][q][r4]) = make_float4(ra[0], ra[1], ra[2], ra[3]);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int t = tid + u * NT; int r, q;
                if (sa_q == 1) { r = t / BK; q = t % BK; } else { q = t / BM; r = t % BM; }
                As[bf][q][r] = ra[u];
            }
        }
        if constexpr (VB == 1) {
            const int r = tid >> 1, q4 = (tid & 1) * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) Bs[bf][q4 + k][r] = rb[k];
        } else if constexpr (VB == 2) {
            const int q = tid >> 5, r4 = (tid & 31) * 4;
            *reinterpret_cast<float4*>(&Bs[bf][q][r4]) = make_float4(rb[0], rb[1], rb[2], rb[3]);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int t = tid + u * NT; int r, q;
                if (sb_j == 1) { q = t / BN; r = t % BN; } else { r = t / BK; q = t % BK; }
                Bs[bf][q][r] = rb[u];
            }
        }
    };

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;

    int bf = 0;
    if (q_awal < q_akhir) { muat(q_awal); simpan(0); }
    __syncthreads();
    for (int q0 = q_awal; q0 < q_akhir; q0 += BK) {
        const bool lanjut = q0 + BK < q_akhir;
        if (lanjut) muat(q0 + BK);
        #pragma unroll
        for (int q = 0; q < BK; ++q) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[bf][q][4 * ty]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[bf][q][64 + 4 * ty]);
            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[bf][q][4 * tx]);
            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[bf][q][64 + 4 * tx]);
            const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        if (lanjut) simpan(bf ^ 1);
        __syncthreads();
        bf ^= 1;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int ii = ib + (i < 4 ? 4 * ty + i : 64 + 4 * ty + (i - 4));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int jj = jb + (j < 4 ? 4 * tx + j : 64 + 4 * tx + (j - 4));
            if (ii < m && jj < n) {
                if (S > 1) parsial[((size_t)blockIdx.z) * m * n + (size_t)ii * n + jj] = (gk_parsial_t)acc[i][j];
                else { float* C = c + z * strideC + (size_t)ii * n + jj; if (akumulasi) *C += acc[i][j]; else *C = acc[i][j]; }
            }
        }
    }
}

// Pilih jalur muat per operand. Vektor hanya bila tiap float4 utuh-di-dalam atau utuh-di-luar batas, dan sejajar 16 byte.
inline int gk_v3_jalur(const float* p, int s_lintas, int s_q, long long stride, int panjang_lintas, int K, int segL) {
    if (segL > 0 || (reinterpret_cast<uintptr_t>(p) & 15) || (stride & 3)) return 0;
    if (s_q == 1 && (s_lintas & 3) == 0 && (K & 3) == 0) return 1;                      // sumbu K berurutan
    if (s_lintas == 1 && (s_q & 3) == 0 && (panjang_lintas & 3) == 0) return 2;          // sumbu M/N berurutan
    return 0;
}

inline void gk_mm_f32_v3_luncur(const float* a, int sa_i, int sa_q, long long strideA,
                                const float* b, int sb_q, int sb_j, long long strideB,
                                float* c, gk_parsial_t* parsial, long long strideC, int m, int n, int K, int batch, int S,
                                bool akumulasi, int segL, long long segA, long long segB) {
    const int va = gk_v3_jalur(a, sa_i, sa_q, strideA, m, K, segL);
    const int vb = gk_v3_jalur(b, sb_j, sb_q, strideB, n, K, segL);
    dim3 grid((n + 127) / 128, (m + 127) / 128, batch * S);
#define GK_V3(VA_, VB_) gk_mm_f32_v3<VA_, VB_><<<grid, 256, 0, GK_ALIRAN>>>(a, sa_i, sa_q, strideA, b, sb_q, sb_j, strideB, c, parsial, \
                                                                strideC, m, n, K, S, akumulasi, segL, segA, segB)
    switch (va * 3 + vb) {   // (0,0) tak pernah sampai sini (pemanggil memakai kernel v2)
        case 1: GK_V3(0, 1); break; case 2: GK_V3(0, 2); break;
        case 3: GK_V3(1, 0); break; case 4: GK_V3(1, 1); break; case 5: GK_V3(1, 2); break;
        case 6: GK_V3(2, 0); break; case 7: GK_V3(2, 1); break; default: GK_V3(2, 2); break;
    }
#undef GK_V3
}
#endif
