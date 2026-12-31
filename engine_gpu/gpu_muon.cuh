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
// KERNEL (dirancang bersama algoritmanya): matmul Newton-Schulz lewat tensor core FP16 (gk_mm_tc<__half>, gpu_mm_bf16.cuh)
// dgn akumulasi FP32. Aman karena U dinormalisasi lebih dulu: |elemen| <= 1, nilai singular <= 1 -> semua operand NS
// (X, A = X X^T, B = bA + cA^2) berorde 1, jauh di dalam jangkauan FP16. Matriks dikelompokkan per bentuk (m x n, m <= n;
// yang lebih tinggi daripada lebar ditranspos saat disalin ke ruang kerja) -> satu matmul ber-batch per kelompok.
// Di L4 d356: 16 matriks 356x356 (W_q/W_k/W_v/W_o x 4 blok) + 8 matriks 356x1424 (W_ff1, W_ff2^T).
// ============================================================================
#pragma once
#include <vector>
#include <cmath>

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
struct GkMuonGrup { int m, n, z, k0; long long off; };
struct GkMuonRuang {
    int n_blok = -1;
    std::vector<GkMatMuon> mat;
    std::vector<GkMuonGrup> grup;
    GkMatMuon* d_mat = nullptr;
    float** d_w = nullptr; const float** d_g = nullptr; float** d_m = nullptr;
    int2* d_potong = nullptr; int n_potong = 0;
    float *X = nullptr, *Y = nullptr, *A = nullptr, *B = nullptr;
    double* d_sumsq = nullptr;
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
// Tahap 2: normalisasi Frobenius per matriks (kelompok: z matriks m x n bersebelahan mulai k0).
__global__ void gk_muon_normal(float* __restrict__ X, const double* __restrict__ sumsq, long long mn, int z, int k0) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mn * z) return;
    X[i] = (float)(X[i] / (sqrt(sumsq[k0 + i / mn]) + 1e-7));
}
__global__ void gk_muon_gabung(float* __restrict__ y, const float* __restrict__ x, float a, float b, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * y[i] + b * x[i];
}
__global__ void gk_muon_skala_salin(float* __restrict__ y, const float* __restrict__ x, float a, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i];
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

// Matmul FP16 tensor core dgn split-K seperti gpu_mm_df64 (sasaran ~4 blok per SM).
inline void gk_muon_mm(const float* a, int sa_i, int sa_q, long long sA, const float* b, int sb_q, int sb_j, long long sB,
                       float* c, long long sC, int m, int n, int K, int z, bool akumulasi) {
    const long long ubin = (long long)((m + 127) / 128) * ((n + 127) / 128) * z;
    const int SASARAN = 4 * gk_jumlah_sm();
    int S = 1;
    if (ubin < SASARAN && K >= 128) { S = (int)((SASARAN + ubin - 1) / ubin); S = std::min(S, K / 64); S = std::min(S, 32); if (S < 1) S = 1; }
    gk_parsial_t* parsial = (S > 1) ? reinterpret_cast<gk_parsial_t*>(
        gk_ruang_parsial(((size_t)S * m * n * z * sizeof(gk_parsial_t) + sizeof(double) - 1) / sizeof(double))) : nullptr;
    gk_mm_tc_luncur<__half>(a, sa_i, sa_q, sA, b, sb_q, sb_j, sB, c, parsial, sC, m, n, K, z, S, akumulasi, 0, 0, 0, 0);
    if (S > 1) {
        const long long total = (long long)m * n * z;
        gk_mm_reduksi_parsial<<<(unsigned)((total + 255) / 256), 256>>>(parsial, c, sC, m, n, S, z, akumulasi);
    }
}
// Newton-Schulz kuintik pada satu kelompok; masukan di X (sudah dinormalisasi), keluaran di X atau Y (dikembalikan).
inline float* gk_muon_ns(const GkMuonGrup& g, float* X, float* Y, float* A, float* B) {
    const int m = g.m, n = g.n, z = g.z;
    const long long mn = (long long)m * n, mm = (long long)m * m;
    const unsigned bx = (unsigned)((mn * z + 255) / 256), ba = (unsigned)((mm * z + 255) / 256);
    for (int it = 0; it < GK_MUON_ITER; ++it) {
        gk_muon_mm(X, n, 1, mn, X, 1, n, mn, A, mm, m, m, n, z, false);              // A = X X^T
        gk_muon_mm(A, m, 1, mm, A, m, 1, mm, B, mm, m, m, m, z, false);              // B = A A
        gk_muon_gabung<<<ba, 256>>>(B, A, GK_NS_C, GK_NS_B, mm * z);                 // B = c A^2 + b A
        gk_muon_skala_salin<<<bx, 256>>>(Y, X, GK_NS_A, mn * z);                     // Y = a X
        gk_muon_mm(B, m, 1, mm, X, n, 1, mn, Y, mn, m, n, m, z, true);               // Y += B X
        std::swap(X, Y);
    }
    return X;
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
    std::vector<int2> pot;
    for (int k = 0; k < (int)urut.size(); ++k)
        for (int a = 0; a < urut[k].r * urut[k].c; a += GK_MUON_POTONG) pot.push_back(make_int2(k, a));
    long long maks_mm = 0;
    for (auto& g : grup) maks_mm = std::max(maks_mm, (long long)g.m * g.m * g.z);
    if (R.d_mat) {   // bangun ulang (growing): bebaskan yang lama
        cudaFree(R.d_mat); cudaFree(R.d_w); cudaFree(R.d_g); cudaFree(R.d_m); cudaFree(R.d_potong);
        cudaFree(R.X); cudaFree(R.Y); cudaFree(R.A); cudaFree(R.B); cudaFree(R.d_sumsq);
    }
    CUDA_CHECK(cudaMalloc(&R.d_mat, sizeof(GkMatMuon) * urut.size()));
    CUDA_CHECK(cudaMalloc(&R.d_w, sizeof(float*) * hw.size()));
    CUDA_CHECK(cudaMalloc(&R.d_g, sizeof(float*) * hg.size()));
    CUDA_CHECK(cudaMalloc(&R.d_m, sizeof(float*) * hm.size()));
    CUDA_CHECK(cudaMalloc(&R.d_potong, sizeof(int2) * pot.size()));
    CUDA_CHECK(cudaMalloc(&R.X, sizeof(float) * off)); CUDA_CHECK(cudaMalloc(&R.Y, sizeof(float) * off));
    CUDA_CHECK(cudaMalloc(&R.A, sizeof(float) * maks_mm)); CUDA_CHECK(cudaMalloc(&R.B, sizeof(float) * maks_mm));
    CUDA_CHECK(cudaMalloc(&R.d_sumsq, sizeof(double) * urut.size()));
    CUDA_CHECK(cudaMemcpy(R.d_mat, urut.data(), sizeof(GkMatMuon) * urut.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(R.d_w, hw.data(), sizeof(float*) * hw.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(R.d_g, hg.data(), sizeof(float*) * hg.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(R.d_m, hm.data(), sizeof(float*) * hm.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(R.d_potong, pot.data(), sizeof(int2) * pot.size(), cudaMemcpyHostToDevice));
    R.mat = urut; R.grup = grup; R.n_potong = (int)pot.size(); R.total = off; R.n_blok = (int)md.blocks.size();
}

// Satu langkah Muon untuk semua matriks blok. skala x *klip (nullptr = 1) = faktor gradien tertunda (sama dgn Adam K4).
inline void gk_muon_langkah(GpuModel& md, double lr, double wd, double skala, const float* klip) {
    GkMuonRuang& R = gk_muon_ruang();
    if (R.n_blok != (int)md.blocks.size()) gk_muon_siapkan(md);
    CUDA_CHECK(cudaMemsetAsync(R.d_sumsq, 0, sizeof(double) * R.mat.size()));
    gk_muon_siap<<<R.n_potong, 256>>>(R.d_mat, R.d_potong, R.d_g, R.d_m, R.X, R.d_sumsq, (float)skala, klip);
    float* O = nullptr;
    for (auto& g : R.grup) {
        const long long mn = (long long)g.m * g.n;
        gk_muon_normal<<<(unsigned)((mn * g.z + 255) / 256), 256>>>(R.X + g.off, R.d_sumsq, mn, g.z, g.k0);
        float* h = gk_muon_ns(g, R.X + g.off, R.Y + g.off, R.A, R.B);
        O = (h == R.X + g.off) ? R.X : R.Y;   // iterasi sama di semua kelompok -> semua hasil di buffer yang sama
    }
    gk_muon_terap<<<R.n_potong, 256>>>(R.d_mat, R.d_potong, R.d_w, O, (float)lr, (float)wd);
}
