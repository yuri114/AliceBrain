// MATMUL FP32 v2 (22 Des 2026, optimasi engine langkah 1) -- disertakan oleh gpu_mm_df64.cuh SESUDAH gk_off_q & ruang parsial.
// Aktif hanya dgn -DGK_MM_F32 -DGK_MM_V2. Antarmuka = gk_mm_df64 (stride umum, batch z, split-K deterministik, K bersegmen,
// akumulasi), jadi semua pemanggil gpu_mm_df64 tercakup tanpa diubah.
//
// Beda dari gk_mm_df64 (ubin 64x64, 4x4 keluaran/thread, satu buffer shared):
//   - ukuran ubin lewat template (BM x BN, langkah reduksi BK, TM x TN keluaran per thread) -> dipilih per bentuk matriks;
//   - DOUBLE BUFFERING: ubin q0+BK dimuat global->register selagi ubin q0 dihitung dari shared, lalu ditulis ke buffer shared
//     kedua -> satu __syncthreads per langkah reduksi, latensi memori global tertutup hitungan;
//   - batas split-K dibulatkan ke kelipatan BK.
// Pemetaan muat = gk_mm_df64: dimensi ber-stride 1 dibuat tercepat antar-thread (coalesced). Baca shared: baris ty + i*(BM/TM),
// kolom tx + j*(BN/TN) -> satu warp membaca <= 2 alamat A (broadcast) & 16+ alamat B berurutan (bebas konflik); tulis C coalesced.
// Akumulasi FP32 biasa (fmaf) = semantik GK_MM_F32; yang berubah hanya urutan penjumlahan antar-ubin split-K.
#pragma once
#include <cstdlib>

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN), 2)   // >= 2 blok/SM (<= 128 register)
gk_mm_f32_v2(const float* __restrict__ a, int sa_i, int sa_q, long long strideA,
             const float* __restrict__ b, int sb_q, int sb_j, long long strideB,
             float* __restrict__ c, double* __restrict__ parsial, long long strideC,
             int m, int n, int K, int S, bool akumulasi, int segL, long long segA, long long segB) {
    constexpr int NT = (BM / TM) * (BN / TN);
    constexpr int GX = BN / TN, GY = BM / TM;
    constexpr int LA = (BM * BK + NT - 1) / NT, LB = (BN * BK + NT - 1) / NT;
    __shared__ float As[2][BK][BM + 4];
    __shared__ float Bs[2][BK][BN + 4];
    const int tid = threadIdx.x, tx = tid % GX, ty = tid / GX;
    const int ib = blockIdx.y * BM, jb = blockIdx.x * BN;
    const int z = blockIdx.z / S, s = blockIdx.z % S;
    const int per = (((K + S - 1) / S) + BK - 1) / BK * BK;
    const int q_awal = min(K, s * per), q_akhir = min(K, q_awal + per);
    const float* A = a + z * strideA;
    const float* B = b + z * strideB;
    float ra[LA], rb[LB];

    // posisi (r, q) elemen ke-u milik thread ini di ubin A / B (sama utk muat & simpan)
    auto posA = [&](int t, int& r, int& q) { if (sa_q == 1) { r = t / BK; q = t % BK; } else { q = t / BM; r = t % BM; } };
    auto posB = [&](int t, int& r, int& q) { if (sb_j == 1) { q = t / BN; r = t % BN; } else { r = t / BK; q = t % BK; } };
    auto muat = [&](int q0) {
        #pragma unroll
        for (int u = 0; u < LA; ++u) {
            const int t = tid + u * NT; float v = 0.f;
            if (t < BM * BK) { int r, q; posA(t, r, q);
                if (ib + r < m && q0 + q < q_akhir) v = A[(size_t)(ib + r) * sa_i + gk_off_q(q0 + q, sa_q, segL, segA)]; }
            ra[u] = v;
        }
        #pragma unroll
        for (int u = 0; u < LB; ++u) {
            const int t = tid + u * NT; float v = 0.f;
            if (t < BN * BK) { int r, q; posB(t, r, q);
                if (jb + r < n && q0 + q < q_akhir) v = B[gk_off_q(q0 + q, sb_q, segL, segB) + (size_t)(jb + r) * sb_j]; }
            rb[u] = v;
        }
    };
    auto simpan = [&](int buf) {
        #pragma unroll
        for (int u = 0; u < LA; ++u) { const int t = tid + u * NT; if (t < BM * BK) { int r, q; posA(t, r, q); As[buf][q][r] = ra[u]; } }
        #pragma unroll
        for (int u = 0; u < LB; ++u) { const int t = tid + u * NT; if (t < BN * BK) { int r, q; posB(t, r, q); Bs[buf][q][r] = rb[u]; } }
    };

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;

    int buf = 0;
    if (q_awal < q_akhir) { muat(q_awal); simpan(0); }
    __syncthreads();
    for (int q0 = q_awal; q0 < q_akhir; q0 += BK) {
        const bool lanjut = q0 + BK < q_akhir;
        if (lanjut) muat(q0 + BK);                 // global -> register, tertutup hitungan di bawah
        #pragma unroll
        for (int q = 0; q < BK; ++q) {
            float av[TM], bv[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) av[i] = As[buf][q][ty + i * GY];
            #pragma unroll
            for (int j = 0; j < TN; ++j) bv[j] = Bs[buf][q][tx + j * GX];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        if (lanjut) simpan(buf ^ 1);               // buffer lain terakhir dibaca langkah sebelumnya (sudah disinkronkan)
        __syncthreads();
        buf ^= 1;
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ii = ib + ty + i * GY;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int jj = jb + tx + j * GX;
            if (ii < m && jj < n) {
                if (S > 1) parsial[((size_t)blockIdx.z) * m * n + (size_t)ii * n + jj] = (double)acc[i][j];
                else { float* C = c + z * strideC + (size_t)ii * n + jj; if (akumulasi) *C += acc[i][j]; else *C = acc[i][j]; }
            }
        }
    }
}

// Konfigurasi ubin. Indeks 0 = kernel lama (gk_mm_df64, dipakai utk bentuk kecil). GK_MM_KONFIG=<i> (lingkungan) memaksa satu
// konfigurasi utk SEMUA panggilan -- hanya utk penyetelan/uji; tanpa itu dipilih heuristik gk_pilih_konfig.
struct GkKonfigMM { int bm, bn; };
static const GkKonfigMM GK_KONFIG_MM[] = {{64, 64}, {128, 128}, {128, 64}, {64, 128}, {64, 64}};
// 1: 128x128 BK8  8x8/thread 256 thr | 2: 128x64 BK16 8x4 256 | 3: 64x128 BK16 4x8 256 | 4: 64x64 BK16 4x4 256 (v2, prefetch)

inline int gk_paksa_konfig() {
    static int v = [] { const char* e = std::getenv("GK_MM_KONFIG"); return e ? std::atoi(e) : -1; }();
    return v;
}
// Heuristik (23 Des 2026, dari uji_mm.cu di 80 W): ubin 128x128 (k1, + split-K bila blok sedikit) tercepat atau seri di
// SEMUA bentuk blok L4 d356, termasuk yang sempit (n=89 Q/K/V z12: 0,37 vs 0,54 ms kernel lama; 1024x356: 0,12-0,48 vs
// 0,16-0,67 ms ubin kecil). Ubin kecil k2-k4 tak pernah menang berarti -> hanya dipakai lewat GK_MM_KONFIG.
// Bentuk atensi (m = panjang konteks 64) tetap ke kernel lama.
inline int gk_pilih_konfig(int m, int n, int K, int batch) {
    const int paksa = gk_paksa_konfig();
    if (paksa >= 0) return paksa;
    (void)n; (void)batch;
    if (m < 128 || K < 64) return 0;
    return 1;
}

// Jalankan konfigurasi k (1..4). Split-K bila blok terlalu sedikit utk mengisi GPU (deterministik: parsial double + reduksi berurutan).
inline void gpu_mm_f32_v2(int k, const float* a, int sa_i, int sa_q, long long strideA,
                          const float* b, int sb_q, int sb_j, long long strideB,
                          float* c, long long strideC, int m, int n, int K, int batch, bool akumulasi,
                          int segL, long long segA, long long segB) {
    const auto& g = GK_KONFIG_MM[k];
    const long long ubin = (long long)((m + g.bm - 1) / g.bm) * ((n + g.bn - 1) / g.bn) * batch;
    const int SASARAN = 60;                     // ~2 blok 256 thread per SM di 30 SM
    int S = 1;
    if (ubin < SASARAN && K >= 256) S = std::max(1, std::min({(int)((SASARAN + ubin - 1) / ubin), K / 128, 16}));
    // Batas panjang reduksi FP32 per potongan (K2, 23 Des 2026): kepala dx punya K = vocab 8000; tanpa batas ini v2 memotong
    // jadi 3 x ~2700 suku dan galat gradien ln_akhir naik 1e-6 -> 4e-5. Potongan <= GK_MM_K_POTONG menyamai jalur tervalidasi
    // (16 x 500). Parsial tetap double, reduksi berurutan -> deterministik.
#ifndef GK_MM_K_POTONG
#define GK_MM_K_POTONG 512
#endif
    S = std::max(S, std::min(16, (K + GK_MM_K_POTONG - 1) / GK_MM_K_POTONG));
    double* parsial = (S > 1) ? gk_ruang_parsial((size_t)S * m * n * batch) : nullptr;
    dim3 grid((n + g.bn - 1) / g.bn, (m + g.bm - 1) / g.bm, batch * S);
#define GK_LUNCUR(BM_, BN_, BK_, TM_, TN_) \
    gk_mm_f32_v2<BM_, BN_, BK_, TM_, TN_><<<grid, (BM_ / TM_) * (BN_ / TN_)>>>(a, sa_i, sa_q, strideA, b, sb_q, sb_j, strideB, \
        c, parsial, strideC, m, n, K, S, akumulasi, segL, segA, segB)
    switch (k) {
        case 1: GK_LUNCUR(128, 128, 8, 8, 8); break;
        case 2: GK_LUNCUR(128, 64, 16, 8, 4); break;
        case 3: GK_LUNCUR(64, 128, 16, 4, 8); break;
        default: GK_LUNCUR(64, 64, 16, 4, 4); break;
    }
#undef GK_LUNCUR
    if (S > 1) {
        const long long total = (long long)m * n * batch;
        gk_mm_reduksi_parsial<<<(unsigned)((total + 255) / 256), 256>>>(parsial, c, strideC, m, n, S, batch, akumulasi);
    }
}
