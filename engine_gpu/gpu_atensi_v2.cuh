// ATENSI v2 (25 Des 2026, optimasi engine paket 2) -- aktif dgn -DGK_ATN_V2. Disertakan gpu_kernels.cuh sesudah gk_grid1d.
//
// Rantai lama per head: mm_qk -(scale)-> scores -(+mask)-> scores_masked -(softmax)-> attn_w = 3 kernel + 2 buffer perantara
// (val+grad), softmax satu thread per baris (1.024 thread, akses berjarak 64). Profil paket 1: softmax fwd+bwd ~1 ms per langkah.
//
// v2 = satu kernel maju & satu kernel mundur, aritmetika & URUTAN PERSIS sama dgn rantai lama:
//   maju : x = mm*scale (float) + mask (float); maks; e = expf(x - maks); jumlah float berurutan j = 0..n-1; attn_w = e / jumlah.
//   mundur: S = sum_k dc_k*c_k double berurutan; v = (float)(c_j*(dc_j - S)); mm.grad += v*scale. Rantai lama menulis v ke
//          scores_masked.grad (dinolkan), menyalinnya ke scores.grad (dinolkan), lalu mm.grad += scores.grad*scale -> nilainya sama.
// Buffer scores & scores_masked tak dialokasikan lagi (lihat buat_gpu_block).
#pragma once
#ifdef GK_ATN_V2
#if defined(GK_BLOK_DOUBLE) || defined(GK_NAIF)
#error "GK_ATN_V2 hanya utk jalur gpu_mm_df64 (bukan GK_BLOK_DOUBLE / GK_NAIF)"
#endif

// Satu THREAD per baris (urutan hitung & paralelisme = kernel lama), tapi ubin GK_ATN_B baris x n dimuat/ditulis ke memori
// shared secara COALESCED (kernel lama membaca global berjarak n antar-thread). Versi pertama (warp per baris, lane 0 menjumlah)
// identik bit tapi lebih lambat: 31 lane menganggur selama penjumlahan berurutan.
constexpr int GK_ATN_B = 64;     // baris per blok (= thread per blok)

__global__ void gk_atn_maju_v2(const float* __restrict__ mm, const float* __restrict__ mask, float* __restrict__ attn_w,
                               float scale, int rows, int n, int T) {
    extern __shared__ float ubin[];                           // [GK_ATN_B][n + 1]
    const int r0 = blockIdx.x * GK_ATN_B, nb = min(GK_ATN_B, rows - r0), ld = n + 1;
    for (int t = threadIdx.x; t < nb * n; t += blockDim.x) {  // muat coalesced + scale + mask
        const int r = t / n, j = t % n, i = r0 + r;
        // __fmul_rn/__fadd_rn: CEGAH FMA -- rantai lama MENYIMPAN mm*scale (dibulatkan) baru menambah mask.
        ubin[r * ld + j] = __fadd_rn(__fmul_rn(mm[(size_t)i * n + j], scale), mask[(size_t)(i % T) * T + j]);
    }
    __syncthreads();
    const int r = threadIdx.x;
    if (r < nb) {                                             // = gk_softmax_forward, dari shared
        float* a = ubin + r * ld;
        float maxv = a[0];
        for (int j = 1; j < n; ++j) maxv = fmaxf(maxv, a[j]);
        float jumlah = 0.0f;
        for (int j = 0; j < n; ++j) { const float e = expf(a[j] - maxv); a[j] = e; jumlah += e; }
        for (int j = 0; j < n; ++j) a[j] /= jumlah;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < nb * n; t += blockDim.x) { const int rr = t / n, j = t % n; attn_w[(size_t)(r0 + rr) * n + j] = ubin[rr * ld + j]; }
}

// dc = attn_w.grad, c = attn_w.val; mm_grad += v*scale (mm_grad dinolkan sebelumnya -> = round(v*scale), sama dgn rantai lama).
__global__ void gk_atn_mundur_v2(const float* __restrict__ dc, const float* __restrict__ c, float* __restrict__ mm_grad,
                                 float scale, int rows, int n) {
    extern __shared__ float sh[];                             // ud [GK_ATN_B][n+1], uc [GK_ATN_B][n+1]
    const int r0 = blockIdx.x * GK_ATN_B, nb = min(GK_ATN_B, rows - r0), ld = n + 1;
    float* ud = sh; float* uc = sh + GK_ATN_B * ld;
    for (int t = threadIdx.x; t < nb * n; t += blockDim.x) {
        const int r = t / n, j = t % n; const size_t g = (size_t)(r0 + r) * n + j;
        ud[r * ld + j] = dc[g]; uc[r * ld + j] = c[g];
    }
    __syncthreads();
    const int r = threadIdx.x;
    if (r < nb) {                                             // = gk_softmax_backward (+ scale_backward), dari shared
        const float* d = ud + r * ld; float* cc = uc + r * ld;
        double S = 0.0;
        for (int k = 0; k < n; ++k) S += static_cast<double>(d[k]) * static_cast<double>(cc[k]);
        for (int j = 0; j < n; ++j) {
            const double cj = static_cast<double>(cc[j]);
            cc[j] = static_cast<float>(cj * (static_cast<double>(d[j]) - S));   // v (ditimpa di tempat; cc[j] tak dibaca lagi)
        }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < nb * n; t += blockDim.x) {
        const int rr = t / n, j = t % n;
        mm_grad[(size_t)(r0 + rr) * n + j] += uc[rr * ld + j] * scale;
    }
}
inline void gpu_atn_maju_v2(const float* mm, const float* mask, float* attn_w, float scale, int rows, int n, int T) {
    gk_atn_maju_v2<<<(rows + GK_ATN_B - 1) / GK_ATN_B, GK_ATN_B, sizeof(float) * GK_ATN_B * (n + 1)>>>(mm, mask, attn_w, scale, rows, n, T);
}
inline void gpu_atn_mundur_v2(const float* dc, const float* c, float* mm_grad, float scale, int rows, int n) {
    gk_atn_mundur_v2<<<(rows + GK_ATN_B - 1) / GK_ATN_B, GK_ATN_B, sizeof(float) * 2 * GK_ATN_B * (n + 1)>>>(dc, c, mm_grad, scale, rows, n);
}
#endif
