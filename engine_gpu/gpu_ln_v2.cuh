// LAYERNORM v2 (25 Des 2026, optimasi engine paket 2) -- aktif dgn -DGK_LN_V2. Disertakan gpu_kernels.cuh sesudah gk_grid1d.
//
// KENAPA. Profil paket 1 (bench_langkah GK_PROFIL, L4 d356 batch 16): LayerNorm blok = 4,2 ms dari 34 ms per langkah (12%) untuk
// hitungan yang sangat ringan. Kernel lama memakai SATU THREAD PER BARIS (1.024 thread = ~1 warp per SM, tak ada yang menutup
// latensi) dan tiap thread menyapu barisnya sendiri -> antar-thread berjarak n elemen (tak coalesced). Gradien gamma/beta lebih
// buruk: satu thread per KOLOM (356 thread) yang masing-masing mengulang 1.024 baris.
//
// v2: SATU WARP PER BARIS -- lane membaca elemen bersebelahan (coalesced), jumlah per lane digabung lewat shuffle (double),
// hasilnya DISIARKAN dari lane 0 supaya semua lane memakai mean/var/jumlah yang IDENTIK. Rumus PERSIS sama dgn kernel lama
// (hitungan double, simpanan sama); yang berubah hanya URUTAN penjumlahan double (galat ~1e-16 relatif, jauh di bawah pembulatan
// float keluaran). Gamma/beta: blok 32 kolom x 8 baris-thread, baris dipotong S bagian -> parsial double -> dijumlah BERURUTAN
// oleh kernel kedua (deterministik, tanpa atomik).
//
// GK_LN_F32 (25 Des 2026, CALON PAKET 3 -- MENGUBAH NUMERIK, wajib run validasi): hitungan per elemen & reduksi baris dalam FLOAT
// (tipe gk_ln_t), bukan double. Alasan: di GA106 FP64 = 1/64 laju FP32 -> LayerNorm terikat aritmetika double (~1,5 ms/langkah).
// Gamma/beta tetap parsial double (murah, deterministik).
//
// RMSNorm (A2, 27 Des 2026): argumen rms != 0 -> tanpa rata-rata (reduksi pertama DILEWATI), tanpa beta (keluaran g*xhat, dbeta
// tak diisi), backward tanpa suku sum(dxhat). rms = 0 -> hitungan PERSIS seperti sebelumnya.
#pragma once
#ifdef GK_LN_V2
#ifdef GK_LN_F32
typedef float gk_ln_t;
#else
typedef double gk_ln_t;
#endif

template <typename T>
__device__ __forceinline__ T gk_warp_jumlah_d(T v) {             // jumlah warp; SEMUA lane menerima nilai lane 0 (identik)
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return __shfl_sync(0xffffffffu, v, 0);
}

// Forward: TIn = tipe masukan (jalur residual gk_r), TOut = tipe keluaran c (float utk blok, gk_r utk ln_akhir).
template <typename TIn, typename TOut>
__global__ void gk_ln_fwd_v2(const TIn* __restrict__ a, const float* __restrict__ gamma, const float* __restrict__ beta,
                             TOut* __restrict__ c, float* __restrict__ invstd_arr, float* __restrict__ xhat, int m, int n, float eps,
                             int rms) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= m) return;                                   // seragam per warp (blockDim kelipatan 32)
    const TIn* x = a + (size_t)w * n;
    gk_ln_t mean = 0.0;
    if (!rms) {                                           // rms seragam di seluruh grid -> shuffle aman
        gk_ln_t s = 0.0;
        for (int j = lane; j < n; j += 32) s += static_cast<gk_ln_t>(x[j]);
        mean = gk_warp_jumlah_d(s) / n;
    }
    gk_ln_t v = 0.0;
    for (int j = lane; j < n; j += 32) { const gk_ln_t d = static_cast<gk_ln_t>(x[j]) - mean; v += d * d; }
    const gk_ln_t var = gk_warp_jumlah_d(v) / n;
    const gk_ln_t invstd = gk_ln_t(1) / sqrt(var + static_cast<gk_ln_t>(eps));
    if (lane == 0) invstd_arr[w] = static_cast<float>(invstd);
    float* xh_baris = xhat + (size_t)w * n;
    TOut* c_baris = c + (size_t)w * n;
    for (int j = lane; j < n; j += 32) {
        const gk_ln_t xh = (static_cast<gk_ln_t>(x[j]) - mean) * invstd;
        xh_baris[j] = static_cast<float>(xh);
        c_baris[j] = rms ? static_cast<TOut>(static_cast<gk_ln_t>(gamma[j]) * xh)
                         : static_cast<TOut>(static_cast<gk_ln_t>(gamma[j]) * xh + static_cast<gk_ln_t>(beta[j]));
    }
}

// Backward ke masukan: da (gk_r, jalur residual) += ... ; TDc = tipe gradien keluaran (float blok / gk_r ln_akhir).
template <typename TDc>
__global__ void gk_ln_bwd_da_v2(const TDc* __restrict__ dc, const float* __restrict__ gamma, const float* __restrict__ xhat,
                                const float* __restrict__ invstd_arr, gk_r* __restrict__ da, int m, int n, int rms) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= m) return;
    const TDc* d = dc + (size_t)w * n;
    const float* xh = xhat + (size_t)w * n;
    gk_ln_t s1 = 0.0, s2 = 0.0;
    for (int j = lane; j < n; j += 32) {
        const gk_ln_t dxh = static_cast<gk_ln_t>(d[j]) * static_cast<gk_ln_t>(gamma[j]);
        s1 += dxh; s2 += dxh * static_cast<gk_ln_t>(xh[j]);
    }
    const gk_ln_t sum_dxhat = rms ? gk_ln_t(0) : gk_warp_jumlah_d(s1), sum_dxhat_xhat = gk_warp_jumlah_d(s2);
    const gk_ln_t invstd = static_cast<gk_ln_t>(invstd_arr[w]);
    gk_r* out = da + (size_t)w * n;
    for (int j = lane; j < n; j += 32) {
        const gk_ln_t dxh = static_cast<gk_ln_t>(d[j]) * static_cast<gk_ln_t>(gamma[j]);
        out[j] = static_cast<gk_r>(out[j] + (invstd / n) * (n * dxh - sum_dxhat - static_cast<gk_ln_t>(xh[j]) * sum_dxhat_xhat));
    }
}

// Gamma/beta: grid (ceil(n/32), S), blok (32, 8). Parsial[s][0|1][j] lalu dijumlah berurutan atas s.
constexpr int GK_LN_GB_S = 16;
template <typename TDc>
__global__ void gk_ln_gb_parsial_v2(const TDc* __restrict__ dc, const float* __restrict__ xhat, double* __restrict__ parsial,
                                    int m, int n) {
    __shared__ double sg[8][33], sb[8][33];
    const int tx = threadIdx.x, ty = threadIdx.y, j = blockIdx.x * 32 + tx, s = blockIdx.y;
    const int per = (m + GK_LN_GB_S - 1) / GK_LN_GB_S, i0 = s * per, i1 = min(m, i0 + per);
    double dg = 0.0, db = 0.0;
    if (j < n)
        for (int i = i0 + ty; i < i1; i += 8) {
            const double d = static_cast<double>(dc[(size_t)i * n + j]);
            dg += d * static_cast<double>(xhat[(size_t)i * n + j]); db += d;
        }
    sg[ty][tx] = dg; sb[ty][tx] = db;
    __syncthreads();
    if (ty == 0 && j < n) {
        double g = 0.0, b = 0.0;
        #pragma unroll
        for (int y = 0; y < 8; ++y) { g += sg[y][tx]; b += sb[y][tx]; }
        parsial[((size_t)s * 2) * n + j] = g;
        parsial[((size_t)s * 2 + 1) * n + j] = b;
    }
}
__global__ void gk_ln_gb_akhir_v2(const double* __restrict__ parsial, float* dgamma, float* dbeta, int n, int rms) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    double g = 0.0, b = 0.0;
    for (int s = 0; s < GK_LN_GB_S; ++s) { g += parsial[((size_t)s * 2) * n + j]; b += parsial[((size_t)s * 2 + 1) * n + j]; }
    dgamma[j] += static_cast<float>(g);
    if (!rms) dbeta[j] += static_cast<float>(b);
}
inline double* gk_ln_ruang(int n) {     // ruang parsial gamma/beta (tumbuh sesuai kebutuhan, tak pernah dibebaskan)
    static double* p = nullptr; static size_t kap = 0;
    const size_t perlu = (size_t)GK_LN_GB_S * 2 * n;
    if (perlu > kap) { if (p) CUDA_CHECK(cudaFree(p)); CUDA_CHECK(cudaMalloc(&p, sizeof(double) * perlu)); kap = perlu; }
    return p;
}

template <typename TIn, typename TOut>
inline void gk_ln_fwd_v2_luncur(const TIn* a, const float* gamma, const float* beta, TOut* c, float* invstd, float* xhat, int m, int n,
                                int rms) {
    gk_ln_fwd_v2<TIn, TOut><<<(m + 7) / 8, 256>>>(a, gamma, beta, c, invstd, xhat, m, n, 1e-5f, rms);    // 8 baris (warp) per blok
}
template <typename TDc>
inline void gk_ln_bwd_v2_luncur(const TDc* dc, const float* gamma, const float* xhat, const float* invstd, gk_r* da,
                                float* dgamma, float* dbeta, int m, int n, int rms) {
    double* ruang = gk_ln_ruang(n);
    gk_ln_gb_parsial_v2<TDc><<<dim3((n + 31) / 32, GK_LN_GB_S), dim3(32, 8)>>>(dc, xhat, ruang, m, n);
    gk_ln_gb_akhir_v2<<<(n + 255) / 256, 256>>>(ruang, dgamma, dbeta, n, rms);
    gk_ln_bwd_da_v2<TDc><<<(m + 7) / 8, 256>>>(dc, gamma, xhat, invstd, da, m, n, rms);
}
#endif
