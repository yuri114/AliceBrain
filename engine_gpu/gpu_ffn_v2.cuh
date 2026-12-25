// FFN v2 (25 Des 2026, -DGK_FFN_V2): buffer FFN DI TEMPAT, hemat memori, hasil identik bit.
//   Maju : ff_lin1, ff_pre, ff_hidden = SATU buffer (matmul -> +bias di tempat -> relu di tempat);
//          ff_lin2, ff_out = SATU buffer (matmul -> +bias di tempat). Kernel & urutan hitung sama persis.
//   Mundur: topeng relu dibaca dari ff_hidden (h > 0  <=>  pre > 0, termasuk NaN/-0 -> 0), relu-mundur + bias-mundur
//          dilebur di tempat. Nilai grad sama bit: lama ff_pre.grad = 0 + dH*m, ff_lin1.grad = 0 + ff_pre.grad (0+g = g
//          karena g tak pernah -0); bias tetap atomicAdd dgn nilai yg sama (non-deterministik spt sebelumnya).
// Hemat per blok: 2 x R x d_ff (nilai) + 2 x R x d_ff (grad) + R x d_model x 2.
#pragma once
#ifdef GK_FFN_V2
#if defined(GK_BLOK_DOUBLE) || defined(GK_NAIF)
#error "GK_FFN_V2 hanya utk jalur gpu_mm_df64"
#endif

__global__ void gk_ffn_relu_bias_mundur_v2(float* dh, const float* h, float* db, int m, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * n) {
        const float g = 0.0f + dh[idx] * (h[idx] > 0.0f ? 1.0f : 0.0f);   // = gk_relu_backward ke buffer nol
        dh[idx] = 0.0f + g;                                                 // = gk_add_backward ke buffer nol
        atomicAdd(&db[idx % n], g);
    }
}
__global__ void gk_ffn_bias_mundur_v2(const float* dc, float* db, int m, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * n) atomicAdd(&db[idx % n], dc[idx]);   // da += dc ke buffer yg SAMA dgn dc -> dilewati (0+dc = dc)
}
inline void gpu_ffn_relu_bias_mundur_v2(float* dh, const float* h, float* db, int m, int n) {
    GK_JAM("lain: ffn_relu_bias_mundur_v2");
    gk_ffn_relu_bias_mundur_v2<<<gk_grid1d(m * n, 256), 256>>>(dh, h, db, m, n);
}
inline void gpu_ffn_bias_mundur_v2(const float* dc, float* db, int m, int n) {
    GK_JAM("lain: ffn_bias_mundur_v2");
    gk_ffn_bias_mundur_v2<<<gk_grid1d(m * n, 256), 256>>>(dc, db, m, n);
}
#endif
