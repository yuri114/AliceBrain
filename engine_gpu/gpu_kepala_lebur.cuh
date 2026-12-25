// Disertakan di AKHIR gpu_kernels.cuh.
//
// ============================================================================
// KEPALA KELUARAN TERLEBUR (29 Sep 2026) -- operasi seukuran logit (baris x vocab, di batch 16
// = 1024 x 8000 = 8,2 jt elemen) memakan ~29% waktu langkah sesudah matmul dipercepat. Jalur lama:
//   fwd: tied -> logits_pre | + b_out -> logits | CE: tulis e, baca, tulis probs
//   bwd: memset logits.grad & logits_pre.grad | CE bwd: grad += probs - onehot |
//        add bwd: logits_pre.grad += grad, b_out.grad via 8,2 jt atomicAdd ke 8.000 alamat
// Jalur lebur:
//   fwd: tied (+ b_out di dalam kernel) -> logits | CE lebur: max, jumlah, lalu LANGSUNG tulis
//        dlogits = softmax - onehot ke logits.grad (probs tak pernah disimpan)
//   bwd: b_out.grad += jumlah kolom dlogits (double, berurutan, deterministik) | tied bwd pakai
//        logits.grad sebagai dc.
// Rumus softmax & urutan pembulatannya SAMA dengan gk_cross_entropy_forward/backward, jadi
// dlogits identik bit-per-bit; b_out.grad malah lebih teliti (double, tanpa atomic).
// Kernel lama tetap ada untuk pemanggil lain & uji.
// ============================================================================
#pragma once

// `bobot` (30 Sep 2026, SFT): per baris 0/1, nullptr = semua 1 (perilaku lama persis). Baris
// berbobot 0 (token pesan & padding) tidak menyumbang loss dan dlogits-nya NOL -- blok keluar
// sebelum __syncthreads mana pun, seragam untuk semua thread di blok itu.
// `loss_baris` (2 Nov 2026, SFT kontrastif): opsional, -log p(target) per baris (0 utk baris berbobot 0).
// Tak mengubah loss_total maupun dlogits -- nullptr = perilaku lama persis.
// GK_LOGIT_TEMPAT (25 Des 2026): dlogits boleh = logits (buffer sama, hemat R x V float). Tanpa __restrict__ di keduanya, dan
// logit target dibaca SEBELUM penulisan dlogits (dipisah >=1 __syncthreads) -- nilai & urutan hitung tak berubah.
#ifdef GK_LOGIT_TEMPAT
#define GK_CE_RS
#else
#define GK_CE_RS __restrict__
#endif
__global__ void gk_ce_lebur(const float* GK_CE_RS logits, const int* __restrict__ target,
                            float* GK_CE_RS dlogits, float* loss_total, int m, int n,
                            const float* __restrict__ bobot = nullptr, float* __restrict__ loss_baris = nullptr) {
    int i = blockIdx.x;
    if (i >= m) return;
    __shared__ float s_max[CE_THREADS];
    __shared__ double s_sum[CE_THREADS];
    int t = threadIdx.x;
    const float* baris = logits + (size_t)i * n;
    float* gbaris = dlogits + (size_t)i * n;
    if (bobot && bobot[i] == 0.f) {
        for (int j = t; j < n; j += CE_THREADS) gbaris[j] = 0.f;
        if (loss_baris && t == 0) loss_baris[i] = 0.f;
        return;
    }

    float lokal_max = -INFINITY;
    for (int j = t; j < n; j += CE_THREADS) lokal_max = fmaxf(lokal_max, baris[j]);
    s_max[t] = lokal_max;
    __syncthreads();
    for (int langkah = CE_THREADS / 2; langkah > 0; langkah >>= 1) {
        if (t < langkah) s_max[t] = fmaxf(s_max[t], s_max[t + langkah]);
        __syncthreads();
    }
    float maxv = s_max[0];
#ifdef GK_LOGIT_TEMPAT
    const float x_target = (t == 0) ? baris[target[i]] : 0.f;   // dibaca sebelum ditimpa dlogits (ada __syncthreads di antaranya)
#endif
    __syncthreads();

    double lokal_sum = 0.0;
    for (int j = t; j < n; j += CE_THREADS) lokal_sum += expf(baris[j] - maxv);
    s_sum[t] = lokal_sum;
    __syncthreads();
    for (int langkah = CE_THREADS / 2; langkah > 0; langkah >>= 1) {
        if (t < langkah) s_sum[t] += s_sum[t + langkah];
        __syncthreads();
    }
    float jumlah = static_cast<float>(s_sum[0]);

    const int tg = target[i];
    for (int j = t; j < n; j += CE_THREADS) {
        float p = expf(baris[j] - maxv) / jumlah;
        gbaris[j] = p - ((j == tg) ? 1.0f : 0.0f);
    }
    if (t == 0) {
#ifdef GK_LOGIT_TEMPAT
        float p_target = fmaxf(expf(x_target - maxv) / jumlah, 1e-12f);
#else
        float p_target = fmaxf(expf(baris[tg] - maxv) / jumlah, 1e-12f);
#endif
        atomicAdd(loss_total, -logf(p_target));
        if (loss_baris) loss_baris[i] = -logf(p_target);
    }
}
inline void gpu_ce_lebur(const float* logits, const int* target, float* dlogits, float* loss_total, int m, int n,
                         const float* bobot = nullptr, float* loss_baris = nullptr) { GK_JAM("lain: ce_lebur");
    CUDA_CHECK(cudaMemset(loss_total, 0, sizeof(float)));
    gk_ce_lebur<<<m, CE_THREADS>>>(logits, target, dlogits, loss_total, m, n, bobot, loss_baris);
}

// dlogits[i][:] *= skala[i] -- bobot loss RIIL per baris (SFT kontrastif: +1+lambda / -lambda) sesudah forward,
// sebelum backward. Backward linear di dlogits, jadi gradiennya = jumlah berbobot gradien per baris.
__global__ void gk_skala_baris(float* __restrict__ dc, const float* __restrict__ skala, int m, int n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)m * n) dc[idx] *= skala[idx / n];
}
inline void gpu_skala_baris(float* dc, const float* skala, int m, int n) {
    gk_skala_baris<<<gk_grid1d(m * n, 256), 256>>>(dc, skala, m, n);
}

// db[j] += sum_i dc[i][j] -- satu thread per kolom, baca coalesced antar-thread, akumulasi double.
__global__ void gk_jumlah_kolom_tambah(const float* __restrict__ dc, float* __restrict__ db, int m, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    double acc = 0.0;
    for (int i = 0; i < m; ++i) acc += dc[(size_t)i * n + j];
    db[j] += static_cast<float>(acc);
}
inline void gpu_jumlah_kolom_tambah(const float* dc, float* db, int m, int n) { GK_JAM("lain: jumlah_kolom_tambah");
    gk_jumlah_kolom_tambah<<<gk_grid1d(n, 128), 128>>>(dc, db, m, n);
}

__global__ void gk_tambah_bias_baris(float* c, const float* bias, int m, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * n) c[idx] = c[idx] + bias[idx % n];
}
// K2 (23 Des 2026): dgn simpanan float (GK_SIMPAN_F32) + matmul FP32, kepala keluaran = tiga matmul biasa lewat
// gpu_mm_df64 (kernel v2 bila -DGK_MM_V2). x [m x k] = X_norm_akhir, emb [n x k] = emb_karakter (n = vocab), dc [m x n].
#if defined(GK_SIMPAN_F32) && defined(GK_MM_F32)
#define GK_KEPALA_MM 1
inline void gpu_kepala_bwd_mm(const float* x, const float* emb, const float* dc, float* dx, float* demb, int m, int k, int n) {
#if defined(GK_MM_BF16) && defined(GK_MM_BF16_BLOK)
    GkBf16Tahan tahan_bf16;
#endif
#ifdef GK_CABANG_KEPALA   // demb di aliran 2 bersamaan dgn dx: cuma -0,2 ms tapi +36 MiB (dua ruang split-K besar) -> bawaan MATI
    gk_cabang_mulai();
#endif
    gpu_mm_df64(dc, 1, n, 0, x, k, 1, 0, demb, 0, n, k, m, 1, true);    // demb[n x k] += dc^T[n x m] x[m x k]
#ifdef GK_CABANG_KEPALA
    gk_cabang_utama();
#endif
    gpu_mm_df64(dc, n, 1, 0, emb, k, 1, 0, dx, 0, m, k, n, 1, true);    // dx[m x k]   += dc[m x n] emb[n x k]
#ifdef GK_CABANG_KEPALA
    gk_cabang_gabung();
#endif
}
#endif
// Proyeksi tied + bias dalam satu kernel (jalur df64). Dengan -DGK_TIED_DOUBLE: kernel lama + add.
inline void gpu_matmul_tied_forward_bias(const gk_r* x, const gk_r* emb, const float* bias,
                                         float* c, int m, int k, int n) {
    GK_JAM("kepala fwd");
#if defined(GK_MM_BF16) && defined(GK_MM_BF16_BLOK)
    GkBf16Tahan tahan_bf16;
#endif
#if defined(GK_NAIF) || defined(GK_TIED_DOUBLE)
    gpu_matmul_tied_forward(x, emb, c, m, k, n);
    gk_tambah_bias_baris<<<gk_grid1d(m * n, 256), 256>>>(c, bias, m, n);
#elif defined(GK_KEPALA_MM)
    gpu_mm_df64(x, k, 1, 0, emb, 1, k, 0, c, 0, m, n, k, 1, false);      // c[m x n] = x[m x k] emb^T
    gk_tambah_bias_baris<<<gk_grid1d(m * n, 256), 256>>>(c, bias, m, n);
#else
    dim3 block(GK_TS, GK_TS);
    gk_tied_fwd_df64<<<gk_grid_ub(m, n), block>>>(x, emb, c, m, k, n, bias);
#endif
}
