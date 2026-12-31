// Kernel dasar GPU -- versi device dari tiap fungsi engine/tensor.hpp, dipakai
// eksperimen "GPU full-residency" (lihat plan: Eksperimen Lanjutan GPU Full-
// Residency). SEMUA float (bukan double) -- gak ada tax konversi presisi per
// operasi kayak gpu_matmul_shim.cu produksi, karena di sini gak ada boundary
// double di tengah pipeline sama sekali.
//
// File ini HEADER-ONLY, di-include oleh SATU .cu per program (masing-masing
// dikompilasi jadi .exe berdiri sendiri lewat nvcc, gak pernah dilink
// bareng) -- makanya __global__ boleh didefinisikan langsung di sini tanpa
// resiko duplicate symbol.
//
// Konvensi nama & urutan argumen SENGAJA dibikin paralel sama fungsi CPU
// yang jadi acuannya di tensor.hpp (matmul, tambah, dst) supaya gampang
// dicocokin pas baca test_gpu_ops_correctness.cu.
#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
// GK_PROFIL (22 Des 2026, HANYA build ukur): catat waktu GPU per jenis panggilan (event + sinkronisasi), cetak saat keluar.
#ifdef GK_PROFIL
#include <map>
#include <string>
#include <vector>
#include <algorithm>
struct GkProfil {
    std::map<std::string, double> ms; std::map<std::string, long> n;
    ~GkProfil() {
        std::vector<std::pair<double, std::string>> v; double tot = 0;
        for (auto& x : ms) { v.push_back({x.second, x.first}); tot += x.second; }
        std::sort(v.rbegin(), v.rend());
        std::printf("== GK_PROFIL (total terukur %.1f ms)\n", tot);
        for (auto& x : v) std::printf("  %8.1f ms %5.1f%%  x%-6ld %s\n", x.first, 100 * x.first / tot, n[x.second], x.second.c_str());
    }
};
inline GkProfil& gk_profil() { static GkProfil p; return p; }
struct GkJam {
    std::string k; cudaEvent_t a, b;
    explicit GkJam(std::string kk) : k(std::move(kk)) { cudaEventCreate(&a); cudaEventCreate(&b); cudaEventRecord(a); }
    ~GkJam() { cudaEventRecord(b); cudaEventSynchronize(b); float t; cudaEventElapsedTime(&t, a, b);
               gk_profil().ms[k] += t; gk_profil().n[k]++; cudaEventDestroy(a); cudaEventDestroy(b); }
};
#define GK_JAM(nama) GkJam gk_jam_(nama)
#else
#define GK_JAM(nama)
#endif

#define CUDA_CHECK(panggilan) do { \
    cudaError_t err = (panggilan); \
    if (err != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error -- %s (%s:%d)\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

// `threads` SENGAJA TIDAK punya nilai default, dan itu bukan gaya-gayaan.
//
// Dulu defaultnya 256, sementara 12 peluncuran kernel thread-per-baris memakai
// 64 thread/blok -- jadi gridnya dihitung untuk 256 thread tapi yang jalan cuma
// 64. Kernel jadi cuma mengeksekusi ceil(n/256)*64 thread untuk n baris:
//     n <= 64      -> 1 blok x 64 thread >= n  -> KEBETULAN BENAR
//     64 < n <= 256 -> 1 blok x 64 thread <  n -> baris 64..n-1 TIDAK PERNAH DIHITUNG
// Karena seq_len=64, sebagian besar pemanggilan lolos secara kebetulan selama
// berbulan-bulan. Yang TIDAK lolos: dgamma/dbeta layernorm dipanggil dengan
// n = d_model = 96, jadi 32 dari 96 dimensi tiap LayerNorm tidak pernah
// menerima gradient sejak d_model dinaikkan dari 64 ke 96 (perbaikan A2/A3).
// Terbukti lewat engine_gpu/probe_grid_mismatch.cu.
//
// Tanpa default, ketidakcocokan semacam ini jadi kesalahan kompilasi, bukan
// kesalahan diam-diam yang cuma muncul kalau salah satu dimensi melewati 64.
// ============================================================================
// TIPE SIMPANAN (M1+M2, 23 Des 2026). `gk_r` = tipe yang DISIMPAN di memori untuk bobot induk, state optimizer
// (m, v), emb_karakter (val & grad), jalur residual (X0, X2, X_out, dX), dan ruang kerja kepala. Bawaan double =
// engine lama PERSIS (bit-identik). -DGK_SIMPAN_F32 -> float: memori training 32 -> 16 byte/parameter. Hitungan
// DI DALAM kernel (Adam, statistik layernorm, reduksi) tetap di register double; yang turun hanya simpanannya.
// ============================================================================
#ifdef GK_SIMPAN_F32
typedef float gk_r;
#if defined(GK_NAIF) || defined(GK_TIED_DOUBLE) || defined(GK_BLOK_DOUBLE)
#error "GK_SIMPAN_F32 tidak bisa digabung dengan jalur lama GK_NAIF / GK_TIED_DOUBLE / GK_BLOK_DOUBLE"
#endif
#else
typedef double gk_r;
#endif
// Salin host(double) <-> device(gk_r). Format checkpoint & berkas state TETAP double.
inline void gk_unggah(gk_r* dst, const double* src, size_t n) {
#ifdef GK_SIMPAN_F32
    std::vector<float> t(src, src + n);
    CUDA_CHECK(cudaMemcpy(dst, t.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
#else
    CUDA_CHECK(cudaMemcpy(dst, src, sizeof(double) * n, cudaMemcpyHostToDevice));
#endif
}
inline void gk_unduh(double* dst, const gk_r* src, size_t n) {
#ifdef GK_SIMPAN_F32
    std::vector<float> t(n);
    CUDA_CHECK(cudaMemcpy(t.data(), src, sizeof(float) * n, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) dst[i] = static_cast<double>(t[i]);
#else
    CUDA_CHECK(cudaMemcpy(dst, src, sizeof(double) * n, cudaMemcpyDeviceToHost));
#endif
}

static inline dim3 gk_grid1d(int n, int threads) {
    return dim3((n + threads - 1) / threads);
}
static inline dim3 gk_grid2d(int rows, int cols, dim3 block) {
    return dim3((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
}
#include "gpu_ln_v2.cuh"   // LayerNorm v2 (-DGK_LN_V2, 25 Des 2026)
#include "gpu_atensi_v2.cuh"   // atensi scale+mask+softmax terlebur (-DGK_ATN_V2, 25 Des 2026)
#include "gpu_ffn_v2.cuh"      // FFN di tempat, hemat memori (-DGK_FFN_V2, 25 Des 2026)

// ============================================================================
// matmul -- REUSE logika k_forward/k_backward_da/k_backward_db dari
// engine_gpu/gpu_matmul_shim.cu (udah float-native, gak diubah).
// ============================================================================
__global__ void gk_matmul_forward(const float* a, const float* b, float* c, int m, int k, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m && j < n) {
        // Akumulasi DOUBLE walau a/b/c float. INI DISENGAJA dan sudah DIUKUR:
        // sempat dicoba diturunkan ke float (19 Agu 2026) karena FP64 di GPU
        // konsumen throughput-nya 1/64 FP32 -- hasilnya training 22% lebih cepat
        // TAPI val perplexity produksi memburuk 5,3% (432,4 -> 455,2, konsisten
        // di semua 10 epoch, seed & data identik). Jadi dikembalikan ke double.
        // CATATAN: uji trajectory skala kecil (200 chunk) TIDAK menangkap regresi
        // ini (cuma 0,0020%) -- regresinya baru kelihatan di skala produksi
        // (16.472 chunk/epoch, AdaGrad). Kalau mau dicoba turunkan lagi, WAJIB
        // divalidasi dengan run produksi penuh, bukan uji skala kecil.
        double s = 0.0;
        for (int p = 0; p < k; ++p) s += static_cast<double>(a[i * k + p]) * static_cast<double>(b[p * n + j]);
        c[i * n + j] = static_cast<float>(s);
    }
}
// Tersangka utama kenapa presisi di sini penting: buat W_out, loop `j` ini
// menjumlahkan n = vocab_size = 8000 suku -- reduksi TERPANJANG di seluruh
// model, dan justru di situ float32 paling banyak kehilangan digit.
__global__ void gk_matmul_backward_da(const float* dc, const float* b, float* da, int m, int k, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m && p < k) {
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += static_cast<double>(dc[i * n + j]) * static_cast<double>(b[p * n + j]);
        da[i * k + p] += static_cast<float>(s);
    }
}
__global__ void gk_matmul_backward_db(const float* a, const float* dc, float* db, int m, int k, int n) {
    int p = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < k && j < n) {
        double s = 0.0;
        for (int i = 0; i < m; ++i) s += static_cast<double>(a[i * k + p]) * static_cast<double>(dc[i * n + j]);
        db[p * n + j] += static_cast<float>(s);
    }
}
// ============================================================================
// VERSI BERTILING (shared memory) -- dipakai produksi sejak 29 Agt 2026.
//
// KENAPA. bench_produksi.cu di bentuk d160 mengukur keluarga matmul memakan
// 85,8% waktu per langkah (proyeksi kosakata 59,4% + matmul dalam blok 26,4%),
// sementara kernel thread-per-baris yang dulu dicurigai cuma 4,6%. Kernel naif
// di atas memberi satu thread per elemen keluaran tanpa penggunaan ulang data:
// 16 thread yang butuh baris yang sama membacanya 16 kali dari memori global.
//
// KENAPA AMAN. Urutan penjumlahan DIPERTAHANKAN PERSIS -- petak p0 berurutan,
// dan q berurutan di dalam petak -- jadi barisan operasi aritmetikanya identik
// dengan kernel naif; yang berubah cuma jalur data lewat shared memory.
// Diverifikasi di engine_gpu/probe_tiled_matmul.cu & probe_tiled_semua.cu:
// 0 elemen berbeda BIT-PER-BIT di keempat kernel, di bentuk produksi.
//
// Itu penting karena riwayat jalur ini: dua percobaan mempercepat lewat presisi
// (akumulator float -5,3%, operand float -2,2%) sama-sama lolos uji skala kecil
// lalu gagal di run produksi. Karena versi ini identik bit-per-bit, seluruh
// kelas risiko itu tidak berlaku -- tidak ada yang bisa bergeser.
//
// Terukur di bentuk produksi (d160): tied fwd 3,91x, tied demb 2,60x,
// matmul fwd 2,98x, bwd da 2,50x, bwd db 2,84x.
#define GK_TS 16

__global__ void gk_matmul_forward_tiled(const float* __restrict__ a, const float* __restrict__ b,
                                        float* __restrict__ c, int m, int k, int n) {
    __shared__ double sa[GK_TS][GK_TS];
    __shared__ double sb[GK_TS][GK_TS];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int i = blockIdx.y * GK_TS + ty, j = blockIdx.x * GK_TS + tx;
    double s = 0.0;
    for (int p0 = 0; p0 < k; p0 += GK_TS) {
        const int pa = p0 + tx, pb = p0 + ty;
        sa[ty][tx] = (i < m && pa < k) ? static_cast<double>(a[(size_t)i * k + pa]) : 0.0;
        sb[ty][tx] = (pb < k && j < n) ? static_cast<double>(b[(size_t)pb * n + j]) : 0.0;
        __syncthreads();
        const int batas = (k - p0 < GK_TS) ? (k - p0) : GK_TS;
        for (int q = 0; q < batas; ++q) s += sa[ty][q] * sb[q][tx];
        __syncthreads();
    }
    if (i < m && j < n) c[(size_t)i * n + j] = static_cast<float>(s);
}

__global__ void gk_matmul_backward_da_tiled(const float* __restrict__ dc, const float* __restrict__ b,
                                            float* __restrict__ da, int m, int k, int n) {
    __shared__ double sdc[GK_TS][GK_TS];
    __shared__ double sb [GK_TS][GK_TS];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int i = blockIdx.y * GK_TS + ty, p = blockIdx.x * GK_TS + tx;
    double s = 0.0;
    for (int j0 = 0; j0 < n; j0 += GK_TS) {
        const int ja = j0 + tx, jb = j0 + ty;
        sdc[ty][tx] = (i < m && ja < n) ? static_cast<double>(dc[(size_t)i * n + ja]) : 0.0;
        sb [tx][ty] = (p < k && jb < n) ? static_cast<double>(b[(size_t)p * n + jb]) : 0.0;
        __syncthreads();
        const int batas = (n - j0 < GK_TS) ? (n - j0) : GK_TS;
        for (int q = 0; q < batas; ++q) s += sdc[ty][q] * sb[tx][q];
        __syncthreads();
    }
    if (i < m && p < k) da[(size_t)i * k + p] += static_cast<float>(s);
}

__global__ void gk_matmul_backward_db_tiled(const float* __restrict__ a, const float* __restrict__ dc,
                                            float* __restrict__ db, int m, int k, int n) {
    __shared__ double sa [GK_TS][GK_TS];
    __shared__ double sdc[GK_TS][GK_TS];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int p = blockIdx.y * GK_TS + ty, j = blockIdx.x * GK_TS + tx;
    double s = 0.0;
    for (int i0 = 0; i0 < m; i0 += GK_TS) {
        const int ia = i0 + tx, ib = i0 + ty;
        sa [tx][ty] = (ia < m && p < k) ? static_cast<double>(a[(size_t)ia * k + p]) : 0.0;
        sdc[ty][tx] = (ib < m && j < n) ? static_cast<double>(dc[(size_t)ib * n + j]) : 0.0;
        __syncthreads();
        const int batas = (m - i0 < GK_TS) ? (m - i0) : GK_TS;
        for (int q = 0; q < batas; ++q) s += sa[q][ty] * sdc[q][tx];
        __syncthreads();
    }
    if (p < k && j < n) db[(size_t)p * n + j] += static_cast<float>(s);
}

// Deklarasi di muka -- definisinya di gpu_mm_df64.cuh (disertakan di akhir berkas ini).
inline void gpu_mm_df64_forward(const float* a, const float* b, float* c, int m, int k, int n);
inline void gpu_mm_df64_backward(const float* a, const float* b, const float* dc, float* da, float* db, int m, int k, int n);
// Bawaan sejak 29 Sep 2026: df64 + register blocking. -DGK_BLOK_DOUBLE = kernel tiled double lama.
inline void gpu_matmul_forward(const float* a, const float* b, float* c, int m, int k, int n) {
    dim3 block(GK_TS, GK_TS);
#if defined(GK_NAIF)
    gk_matmul_forward<<<gk_grid2d(m, n, block), block>>>(a, b, c, m, k, n);
#elif defined(GK_BLOK_DOUBLE)
    gk_matmul_forward_tiled<<<gk_grid2d(m, n, block), block>>>(a, b, c, m, k, n);
#else
    (void)block;
    gpu_mm_df64_forward(a, b, c, m, k, n);
#endif
}
// da/db DITAMBAH (+=), bukan ditimpa -- caller wajib nolkan dulu di awal step (persis nolkan_grad CPU).
inline void gpu_matmul_backward(const float* a, const float* b, const float* dc, float* da, float* db, int m, int k, int n) {
    dim3 block(GK_TS, GK_TS);
#if defined(GK_NAIF)
    gk_matmul_backward_da<<<gk_grid2d(m, k, block), block>>>(dc, b, da, m, k, n);
    gk_matmul_backward_db<<<gk_grid2d(k, n, block), block>>>(a, dc, db, m, k, n);
#elif defined(GK_BLOK_DOUBLE)
    gk_matmul_backward_da_tiled<<<gk_grid2d(m, k, block), block>>>(dc, b, da, m, k, n);
    gk_matmul_backward_db_tiled<<<gk_grid2d(k, n, block), block>>>(a, dc, db, m, k, n);
#else
    (void)block;
    gpu_mm_df64_backward(a, b, dc, da, db, m, k, n);
#endif
}

// ============================================================================
// tambah -- elementwise + broadcast baris (b_rows==1 berarti disebar ke semua
// baris a, persis semantik tambah() CPU). db pakai atomicAdd (aman dipakai
// baik broadcast maupun tidak, walau non-broadcast sebenarnya gak perlu).
// ============================================================================
__global__ void gk_add_forward(const float* a, const float* b, float* c, int m, int n, int b_rows) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * n) {
        int i = idx / n, j = idx % n;
        c[idx] = a[idx] + b[(b_rows == 1 ? 0 : i) * n + j];
    }
}
__global__ void gk_add_backward(const float* dc, float* da, float* db, int m, int n, int b_rows) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * n) {
        int i = idx / n, j = idx % n;
        da[idx] += dc[idx];
        atomicAdd(&db[(b_rows == 1 ? 0 : i) * n + j], dc[idx]);
    }
}
inline void gpu_add_forward(const float* a, const float* b, float* c, int m, int n, int b_rows) { GK_JAM("lain: add_forward");
    gk_add_forward<<<gk_grid1d(m * n, 256), 256>>>(a, b, c, m, n, b_rows);
}
inline void gpu_add_backward(const float* dc, float* da, float* db, int m, int n, int b_rows) { GK_JAM("lain: add_backward");
    gk_add_backward<<<gk_grid1d(m * n, 256), 256>>>(dc, da, db, m, n, b_rows);
}

// ============================================================================
// kali_skalar -- elementwise skala konstan.
// ============================================================================
__global__ void gk_scale_forward(const float* a, float skalar, float* c, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) c[idx] = a[idx] * skalar;
}
__global__ void gk_scale_backward(const float* dc, float skalar, float* da, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) da[idx] += dc[idx] * skalar;
}
inline void gpu_scale_forward(const float* a, float skalar, float* c, int total) { GK_JAM("lain: scale_forward");
    gk_scale_forward<<<gk_grid1d(total, 256), 256>>>(a, skalar, c, total);
}
inline void gpu_scale_backward(const float* dc, float skalar, float* da, int total) { GK_JAM("lain: scale_backward");
    gk_scale_backward<<<gk_grid1d(total, 256), 256>>>(dc, skalar, da, total);
}

// ============================================================================
// relu
// ============================================================================
__global__ void gk_relu_forward(const float* a, float* c, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) c[idx] = a[idx] > 0.0f ? a[idx] : 0.0f;
}
__global__ void gk_relu_backward(const float* dc, const float* a, float* da, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) da[idx] += dc[idx] * (a[idx] > 0.0f ? 1.0f : 0.0f);
}
inline void gpu_relu_forward(const float* a, float* c, int total) { GK_JAM("lain: relu_forward");
    gk_relu_forward<<<gk_grid1d(total, 256), 256>>>(a, c, total);
}
inline void gpu_relu_backward(const float* dc, const float* a, float* da, int total) { GK_JAM("lain: relu_backward");
    gk_relu_backward<<<gk_grid1d(total, 256), 256>>>(dc, a, da, total);
}

// ============================================================================
// SwiGLU (A3, 30 Des 2026) -- pasangan swiglu_tensor (engine/tensor.hpp). pre [m x 2F]: kolom 0..F-1 gerbang g, F..2F-1 naik u;
// h [m x F] = silu(g) * u. Bendera proses gk_ffn_swiglu WAJIB diisi pemanggil SEBELUM buat_gpu_block (bentuk buffer & parameter
// FFN bergantung padanya); upload_block_from_cpu memeriksa bentuknya cocok dgn model CPU.
// ============================================================================
inline bool gk_ffn_swiglu = false;
__global__ void gk_swiglu_forward(const float* pre, float* h, int m, int F) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * F) {
        const int r = idx / F, j = idx - r * F;
        const float g = pre[(size_t)r * 2 * F + j], u = pre[(size_t)r * 2 * F + F + j];
        h[idx] = g / (1.0f + expf(-g)) * u;
    }
}
// dpre ditulis (bukan diakumulasi bila db != nullptr: jalur FFN v2, pola gk_ffn_relu_bias_mundur_v2) / diakumulasi (db == nullptr:
// jalur lama, bias-mundur lewat gpu_add_backward sesudahnya). db: bias b_ff1 [2F], atomicAdd.
__global__ void gk_swiglu_backward(const float* dh, const float* pre, float* dpre, float* db, int m, int F) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * F) {
        const int r = idx / F, j = idx - r * F;
        const size_t ig = (size_t)r * 2 * F + j, iu = ig + F;
        const float g = pre[ig], u = pre[iu], d = dh[idx];
        const float s = 1.0f / (1.0f + expf(-g));
        const float du = d * (g * s), dg = d * u * s * (1.0f + g * (1.0f - s));
        if (db) {
            dpre[ig] = 0.0f + dg; dpre[iu] = 0.0f + du;
            atomicAdd(&db[j], dg); atomicAdd(&db[F + j], du);
        } else {
            dpre[ig] += dg; dpre[iu] += du;
        }
    }
}
inline void gpu_swiglu_forward(const float* pre, float* h, int m, int F) { GK_JAM("lain: swiglu_forward");
    gk_swiglu_forward<<<gk_grid1d(m * F, 256), 256>>>(pre, h, m, F);
}
inline void gpu_swiglu_backward(const float* dh, const float* pre, float* dpre, float* db, int m, int F) { GK_JAM("lain: swiglu_backward");
    gk_swiglu_backward<<<gk_grid1d(m * F, 256), 256>>>(dh, pre, dpre, db, m, F);
}

// ============================================================================
// RoPE (A4, 30 Des 2026) -- pasangan rope_tensor (engine/tensor.hpp). Diterapkan DI TEMPAT pada buffer Q/K gabungan (QKV_val:
// z = 0..2H-1 = Q0..Q(H-1), K0..K(H-1), jarak antar-z `jarak_z`, baris r = urutan*T + t, d_head kolom). Maju memutar nilai;
// mundur memutar gradien dgn sudut -t (putaran ortogonal -> transposnya) SESUDAH atensi-mundur, SEBELUM dW/dX proyeksi QKV
// (dua-duanya hanya butuh QKV_grad & X_norm1, bukan nilai Q/K pra-putar). Tabel cs [T x P x 2] (cos, sin) double dihitung di
// host dgn rope_theta yang SAMA dgn CPU; aritmetika putaran double, hasil dibulatkan ke float. Bendera proses gk_rope WAJIB
// diisi pemanggil SEBELUM buat_gpu_block (pola gk_ffn_swiglu).
// ============================================================================
inline bool gk_rope = false;
// A5 (31 Des 2026): Muon utk matriks blok (engine_gpu/gpu_muon.cuh); bendera se-proses, diisi SEBELUM langkah optimizer pertama.
inline bool gk_muon = false;
__global__ void gk_rope_putar(float* buf, const double* cs, long long jarak_z, int nz, int R, int T, int d_head, int P, int arah) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)nz * R * P;
    if (idx < total) {
        const int i = (int)(idx % P); const long long zr = idx / P;
        const int r = (int)(zr % R), z = (int)(zr / R), t = r % T;
        float* p = buf + z * jarak_z + (long long)r * d_head + 2 * i;
        const double c = cs[((size_t)t * P + i) * 2], s = arah * cs[((size_t)t * P + i) * 2 + 1];
        const double x0 = p[0], x1 = p[1];
        p[0] = static_cast<float>(x0 * c - x1 * s);
        p[1] = static_cast<float>(x0 * s + x1 * c);
    }
}
// arah +1: maju (nilai), -1: mundur (gradien).
inline void gpu_rope_putar(float* buf, const double* cs, long long jarak_z, int nz, int R, int T, int d_head, int P, int arah) {
    GK_JAM("lain: rope");
    const long long total = (long long)nz * R * P;
    gk_rope_putar<<<(unsigned)((total + 255) / 256), 256>>>(buf, cs, jarak_z, nz, R, T, d_head, P, arah);
}

// ============================================================================
// transpos
// ============================================================================
__global__ void gk_transpose_forward(const float* a, float* c, int m, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * n) {
        int i = idx / n, j = idx % n;
        c[j * m + i] = a[idx];
    }
}
__global__ void gk_transpose_backward(const float* dc, float* da, int m, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * n) {
        int i = idx / n, j = idx % n;
        da[idx] += dc[j * m + i];
    }
}
inline void gpu_transpose_forward(const float* a, float* c, int m, int n) {
    gk_transpose_forward<<<gk_grid1d(m * n, 256), 256>>>(a, c, m, n);
}
inline void gpu_transpose_backward(const float* dc, float* da, int m, int n) {
    gk_transpose_backward<<<gk_grid1d(m * n, 256), 256>>>(dc, da, m, n);
}

// ============================================================================
// softmax_baris -- thread PER BARIS (m kecil di produksi -- seq_len<=64 --
// jadi thread-per-baris cukup, gak butuh reduksi paralel dalam-baris).
// ============================================================================
__global__ void gk_softmax_forward(const float* a, float* c, int m, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    float maxv = a[i * n];
    for (int j = 1; j < n; ++j) maxv = fmaxf(maxv, a[i * n + j]);
    float jumlah = 0.0f;
    for (int j = 0; j < n; ++j) {
        float e = expf(a[i * n + j] - maxv);
        c[i * n + j] = e;
        jumlah += e;
    }
    for (int j = 0; j < n; ++j) c[i * n + j] /= jumlah;
}
// Backward softmax dalam bentuk O(n), bukan Jacobian penuh O(n^2).
//
// Turunannya aljabar murni, hasilnya IDENTIK dengan rumus lama:
//     s_j = sum_k dc_k * c_k * (delta_jk - c_j)
//         = dc_j*c_j - c_j * sum_k (dc_k * c_k)
//         = c_j * (dc_j - S)   dengan  S = sum_k dc_k*c_k  dihitung SEKALI per baris.
//
// Versi lama menghitung ulang seluruh jumlah untuk TIAP j. Diukur di bentuk
// produksi (128x128): backward 3,3735 ms vs forward 0,0518 ms pada matriks yang
// SAMA -- 65x lebih lambat, padahal kerjanya secara matematis setara. Dipanggil
// sekali per head per langkah, jadi ongkosnya berlipat 4x per blok.
__global__ void gk_softmax_backward(const float* dc, const float* c, float* da, int m, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    double S = 0.0;
    for (int k = 0; k < n; ++k) S += static_cast<double>(dc[i * n + k]) * static_cast<double>(c[i * n + k]);
    for (int j = 0; j < n; ++j) {
        double cj = static_cast<double>(c[i * n + j]);
        da[i * n + j] += static_cast<float>(cj * (static_cast<double>(dc[i * n + j]) - S));
    }
}
inline void gpu_softmax_forward(const float* a, float* c, int m, int n) { GK_JAM("lain: softmax_forward");
    gk_softmax_forward<<<gk_grid1d(m, 64), 64>>>(a, c, m, n);
}
inline void gpu_softmax_backward(const float* dc, const float* c, float* da, int m, int n) { GK_JAM("lain: softmax_backward");
    gk_softmax_backward<<<gk_grid1d(m, 64), 64>>>(dc, c, da, m, n);
}

// ============================================================================
// layer_norm_baris -- thread-per-baris buat forward (simpan invstd & xhat
// buat backward, persis pola CPU), thread-per-kolom buat dgamma/dbeta,
// thread-per-baris lagi buat da (butuh sum_dxhat per baris, dihitung ulang
// di thread yang sama -- O(n) murah, n=d_model=64 di produksi).
// ============================================================================
__global__ void gk_layernorm_forward(const float* a, const float* gamma, const float* beta,
                                      float* c, float* invstd_arr, float* xhat,
                                      int m, int n, float eps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    double mean = 0.0;
    for (int j = 0; j < n; ++j) mean += static_cast<double>(a[i * n + j]);
    mean /= n;
    double var = 0.0;
    for (int j = 0; j < n; ++j) { double d = static_cast<double>(a[i * n + j]) - mean; var += d * d; }
    var /= n;
    double invstd = 1.0 / sqrt(var + static_cast<double>(eps));
    invstd_arr[i] = static_cast<float>(invstd);
    for (int j = 0; j < n; ++j) {
        double xh = (static_cast<double>(a[i * n + j]) - mean) * invstd;
        xhat[i * n + j] = static_cast<float>(xh);
        c[i * n + j] = static_cast<float>(static_cast<double>(gamma[j]) * xh + static_cast<double>(beta[j]));
    }
}
// rms (A2, 27 Des 2026): 1 = RMSNorm -> dbeta tidak diisi (beta tak dipakai). Lihat gk_norma_rms.
__global__ void gk_layernorm_backward_gamma_beta(const float* dc, const float* xhat,
                                                   float* dgamma, float* dbeta, int m, int n, int rms = 0) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    double dg = 0.0, db = 0.0;
    for (int i = 0; i < m; ++i) {
        dg += static_cast<double>(dc[i * n + j]) * static_cast<double>(xhat[i * n + j]);
        db += static_cast<double>(dc[i * n + j]);
    }
    dgamma[j] += static_cast<float>(dg);
    if (!rms) dbeta[j] += static_cast<float>(db);
}
__global__ void gk_layernorm_backward_da(const float* dc, const float* gamma, const float* xhat,
                                          const float* invstd_arr, float* da, int m, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    double invstd = static_cast<double>(invstd_arr[i]);
    double sum_dxhat = 0.0, sum_dxhat_xhat = 0.0;
    for (int j = 0; j < n; ++j) {
        double dxh = static_cast<double>(dc[i * n + j]) * static_cast<double>(gamma[j]);
        sum_dxhat += dxh;
        sum_dxhat_xhat += dxh * static_cast<double>(xhat[i * n + j]);
    }
    for (int j = 0; j < n; ++j) {
        double dxh = static_cast<double>(dc[i * n + j]) * static_cast<double>(gamma[j]);
        da[i * n + j] += static_cast<float>((invstd / n) * (n * dxh - sum_dxhat - static_cast<double>(xhat[i * n + j]) * sum_dxhat_xhat));
    }
}
inline void gpu_layernorm_forward(const float* a, const float* gamma, const float* beta,
                                   float* c, float* invstd_arr, float* xhat, int m, int n) {
    gk_layernorm_forward<<<gk_grid1d(m, 64), 64>>>(a, gamma, beta, c, invstd_arr, xhat, m, n, 1e-5f);
}
inline void gpu_layernorm_backward(const float* dc, const float* gamma, const float* xhat,
                                    const float* invstd_arr, float* da, float* dgamma, float* dbeta,
                                    int m, int n) {
    gk_layernorm_backward_gamma_beta<<<gk_grid1d(n, 64), 64>>>(dc, xhat, dgamma, dbeta, m, n);
    gk_layernorm_backward_da<<<gk_grid1d(m, 64), 64>>>(dc, gamma, xhat, invstd_arr, da, m, n);
}

// ============================================================================
// cross_entropy_baris -- softmax+NLL per baris (thread-per-baris), loss total
// direduksi lewat atomicAdd (m kecil = seq_len, murah). backward pakai
// dloss=1.0 HARDCODED -- di arsitektur ini cross_entropy SELALU node akar
// (satu-satunya scalar output graph), grad seed root selalu 1.0 (persis
// backward() CPU yang isi root->grad = 1.0 sebelum jalan mundur).
// ============================================================================
// SATU BLOK per baris dengan reduksi paralel -- bukan satu THREAD per baris.
//
// Versi lama meluncurkan m thread (m = seq_len = 128, cuma 4 warp) dan tiap thread
// menyeret loop sepanjang n = vocab = 8000 sebanyak TIGA kali (max, jumlah,
// normalisasi) = 24.000 iterasi serial. Diukur 4,4427 ms di bentuk produksi --
// lebih dari separuh seluruh waktu forward (8,1 ms), padahal kerjanya sepele.
// Aksesnya juga tidak ter-coalesce: thread bertetangga membaca baris yang berjauhan.
//
// Sekarang: 128 blok x 256 thread, tiap blok menangani satu baris. Thread dalam blok
// membaca elemen bersebelahan (coalesced) dan mereduksi lewat shared memory.
#define CE_THREADS 256
__global__ void gk_cross_entropy_forward(const float* logits, const int* target, float* probs,
                                          float* loss_total, int m, int n) {
    int i = blockIdx.x;
    if (i >= m) return;
    __shared__ float s_max[CE_THREADS];
    __shared__ double s_sum[CE_THREADS];
    int t = threadIdx.x;
    const float* baris = logits + (size_t)i * n;
    float* pbaris = probs + (size_t)i * n;

    float lokal_max = -INFINITY;
    for (int j = t; j < n; j += CE_THREADS) lokal_max = fmaxf(lokal_max, baris[j]);
    s_max[t] = lokal_max;
    __syncthreads();
    for (int langkah = CE_THREADS / 2; langkah > 0; langkah >>= 1) {
        if (t < langkah) s_max[t] = fmaxf(s_max[t], s_max[t + langkah]);
        __syncthreads();
    }
    float maxv = s_max[0];
    __syncthreads();

    double lokal_sum = 0.0;
    for (int j = t; j < n; j += CE_THREADS) {
        float e = expf(baris[j] - maxv);
        pbaris[j] = e;
        lokal_sum += e;
    }
    s_sum[t] = lokal_sum;
    __syncthreads();
    for (int langkah = CE_THREADS / 2; langkah > 0; langkah >>= 1) {
        if (t < langkah) s_sum[t] += s_sum[t + langkah];
        __syncthreads();
    }
    float jumlah = static_cast<float>(s_sum[0]);
    __syncthreads();

    for (int j = t; j < n; j += CE_THREADS) pbaris[j] /= jumlah;
    __syncthreads();

    if (t == 0) {
        float p_target = fmaxf(pbaris[target[i]], 1e-12f);
        atomicAdd(loss_total, -logf(p_target));
    }
}
__global__ void gk_cross_entropy_backward(const float* probs, const int* target, float* dlogits, int m, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * n) {
        int i = idx / n, j = idx % n;
        float delta = (j == target[i]) ? 1.0f : 0.0f;
        dlogits[idx] += (probs[idx] - delta);  // dloss (grad seed root) == 1.0, dihilangin dari rumus
    }
}
inline void gpu_cross_entropy_forward(const float* logits, const int* target, float* probs,
                                       float* loss_total, int m, int n) {
    CUDA_CHECK(cudaMemset(loss_total, 0, sizeof(float)));
    gk_cross_entropy_forward<<<m, CE_THREADS>>>(logits, target, probs, loss_total, m, n);
}
inline void gpu_cross_entropy_backward(const float* probs, const int* target, float* dlogits, int m, int n) {
    gk_cross_entropy_backward<<<gk_grid1d(m * n, 256), 256>>>(probs, target, dlogits, m, n);
}

// ============================================================================
// Embedding gabungan -- fusi ambil_baris(emb_karakter,tok) + ambil_baris(emb_posisi,t)
// + tambah + gabung_baris jadi SATU kernel (persis yang dilakukan baris
// forward_transformer() CPU buat bangun X awal). token_id boleh berulang di
// dalam satu chunk -> grad ke emb_karakter WAJIB atomicAdd. Posisi t selalu
// unik per baris -> gak butuh atomic tapi dipakai juga biar kode seragam.
// ============================================================================
__global__ void gk_embed_forward(const float* emb_karakter, const float* emb_posisi,
                                  const int* token_id, float* X, int panjang, int d_model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < panjang * d_model) {
        int t = idx / d_model, j = idx % d_model;
        X[idx] = emb_karakter[token_id[t] * d_model + j] + emb_posisi[t * d_model + j];
    }
}
__global__ void gk_embed_backward(const float* dX, const int* token_id,
                                   float* d_emb_karakter, float* d_emb_posisi,
                                   int panjang, int d_model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < panjang * d_model) {
        int t = idx / d_model, j = idx % d_model;
        atomicAdd(&d_emb_karakter[token_id[t] * d_model + j], dX[idx]);
        atomicAdd(&d_emb_posisi[t * d_model + j], dX[idx]);
    }
}
inline void gpu_embed_forward(const float* emb_karakter, const float* emb_posisi,
                               const int* token_id, float* X, int panjang, int d_model) {
    gk_embed_forward<<<gk_grid1d(panjang * d_model, 256), 256>>>(emb_karakter, emb_posisi, token_id, X, panjang, d_model);
}
inline void gpu_embed_backward(const float* dX, const int* token_id,
                                float* d_emb_karakter, float* d_emb_posisi, int panjang, int d_model) {
    gk_embed_backward<<<gk_grid1d(panjang * d_model, 256), 256>>>(dX, token_id, d_emb_karakter, d_emb_posisi, panjang, d_model);
}

// ============================================================================
// gabung_kolom (konkatenasi output per-head sepanjang kolom) -- salin
// blok [m,d_head] ke slice kolom [col_offset, col_offset+d_head) dari
// buffer [m, n_total]. Offset antar head gak tumpang tindih -> gak butuh
// atomic di backward.
// ============================================================================
__global__ void gk_copy_into_cols(const float* src, float* dst, int m, int d_head, int n_total, int col_offset) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * d_head) {
        int i = idx / d_head, j = idx % d_head;
        dst[i * n_total + col_offset + j] = src[idx];
    }
}
__global__ void gk_copy_from_cols(const float* ddst, float* dsrc, int m, int d_head, int n_total, int col_offset) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * d_head) {
        int i = idx / d_head, j = idx % d_head;
        dsrc[idx] += ddst[i * n_total + col_offset + j];
    }
}
inline void gpu_copy_into_cols(const float* src, float* dst, int m, int d_head, int n_total, int col_offset) { GK_JAM("lain: copy_into_cols");
    gk_copy_into_cols<<<gk_grid1d(m * d_head, 256), 256>>>(src, dst, m, d_head, n_total, col_offset);
}
inline void gpu_copy_from_cols(const float* ddst, float* dsrc, int m, int d_head, int n_total, int col_offset) { GK_JAM("lain: copy_from_cols");
    gk_copy_from_cols<<<gk_grid1d(m * d_head, 256), 256>>>(ddst, dsrc, m, d_head, n_total, col_offset);
}

// ============================================================================
// adagrad_step -- elementwise, in-place di device (weight TETAP di GPU).
// ============================================================================
// akumulasi DOUBLE (persis AdagradState CPU) -- rumus langkah pertama
// (param -= lr*grad/(sqrt(akum)+eps)) mendekati fungsi tangga lr*sign(grad),
// jadi sensitif banget ke pembalikan tanda akibat presisi. Grad sendiri
// (input float, hasil kernel matmul/layernorm/softmax yang udah diakumulasi
// double secara internal) di-double-kan lagi di sini sebelum dibagi, biar
// pembagian & sqrt-nya juga presisi tinggi -- cuma param (val) yang tetap
// float (itu yang dipakai forward pass berikutnya).
__global__ void gk_adagrad_step(float* param, double* akumulasi, const float* grad, float lr, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        double g = static_cast<double>(grad[idx]);
        akumulasi[idx] += g * g;
        param[idx] -= static_cast<float>(static_cast<double>(lr) * g / (sqrt(akumulasi[idx]) + 1e-8));
    }
}
inline void gpu_adagrad_step(float* param, double* akumulasi, const float* grad, float lr, int total) {
    gk_adagrad_step<<<gk_grid1d(total, 256), 256>>>(param, akumulasi, grad, lr, total);
}

// AdaGrad dengan MASTER COPY double -- pola standar mixed-precision training
// (NVIDIA "Mixed Precision Training", arXiv:1710.03740): update DILAKUKAN ke
// val_master (double, sumber kebenaran, gak pernah kena rounding float
// berulang tiap langkah), lalu val_compute (float, dipakai forward/backward
// selanjutnya) di-REFRESH dari val_master. Beda dari gk_adagrad_step biasa
// (yang update LANGSUNG ke buffer float -- persis pola yang di paper
// terbukti bikin ~80% kerugian akurasi dibanding pakai master copy) --
// awalnya cuma dipakai W_out (GpuParamD, full double, gak perlu working
// copy terpisah karena compute-nya sendiri double). Sekarang diperluas ke
// SEMUA parameter setelah kebukti lewat instrumentasi (test_adagrad_drift.cu)
// parameter TANPA master copy (kayak ln1_gamma) ikut menyimpang besar juga.
__global__ void gk_adagrad_step_master(gk_r* val_master, float* val_compute, gk_r* akumulasi,
                                        const float* grad, double lr, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        double g = static_cast<double>(grad[idx]);
        double a = static_cast<double>(akumulasi[idx]) + g * g;
        akumulasi[idx] = static_cast<gk_r>(a);
        double vm = static_cast<double>(val_master[idx]) - lr * g / (sqrt(a) + 1e-8);
        val_master[idx] = static_cast<gk_r>(vm);
        val_compute[idx] = static_cast<float>(vm);
    }
}
inline void gpu_adagrad_step_master(gk_r* val_master, float* val_compute, gk_r* akumulasi,
                                     const float* grad, double lr, int total) {
    gk_adagrad_step_master<<<gk_grid1d(total, 256), 256>>>(val_master, val_compute, akumulasi, grad, lr, total);
}

// ============================================================================
// Adam -- pengganti AdaGrad, dicoba setelah riset (WebSearch) nemuin AdaGrad
// punya kelemahan TERKENAL: akumulasi (v) cuma NAIK terus (gak pernah
// "lupa"), learning rate efektif MENYUSUT TERUS sampai training macet total
// -- ini PERSIS pola yang kebukti lewat instrumentasi (test_adagrad_drift.cu):
// Wout_akum_sum GPU terus tumbuh, loss GPU mentok abis beberapa ratus
// langkah. Adam pakai EXPONENTIAL MOVING AVERAGE (beta2, "melupakan" nilai
// lama) buat v, PLUS momentum (m, beta1) -- gak pernah "kehabisan" learning
// rate kayak AdaGrad. Dipakai SEMUA LLM produksi (termasuk yang ngelatih
// Gemma2/Qwen), belum pernah dicoba di AliceBrain sama sekali.
// m/v DOUBLE (master, persis pola sebelumnya) -- param_compute (float)
// di-refresh dari param_master tiap langkah, sama kayak AdaGrad master-copy.
// `weight_decay` > 0 -> AdamW (decoupled). Lihat catatan di engine/tensor.hpp.
// Hitungan di register double; m, v, val_master DISIMPAN gk_r. Dgn gk_r = double identik bit dgn versi lama.
// Dgn GK_SIMPAN_F32 val_master boleh = val_compute (alamat sama): keduanya ditulis nilai yang sama.
__global__ void gk_adam_step_master(gk_r* val_master, float* val_compute, gk_r* m, gk_r* v,
                                     const float* grad, double lr, double beta1, double beta2,
                                     double eps, double koreksi_bias1, double koreksi_bias2,
                                     double weight_decay, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        double g = static_cast<double>(grad[idx]);
        double mm = beta1 * static_cast<double>(m[idx]) + (1.0 - beta1) * g;
        double vv = beta2 * static_cast<double>(v[idx]) + (1.0 - beta2) * g * g;
        m[idx] = static_cast<gk_r>(mm);
        v[idx] = static_cast<gk_r>(vv);
        double m_hat = mm / koreksi_bias1;
        double v_hat = vv / koreksi_bias2;
        double langkah_adam = m_hat / (sqrt(v_hat) + eps);
        double vm = static_cast<double>(val_master[idx]);
        vm -= lr * (langkah_adam + weight_decay * vm);
        val_master[idx] = static_cast<gk_r>(vm);
        val_compute[idx] = static_cast<float>(vm);
    }
}
inline void gpu_adam_step_master(gk_r* val_master, float* val_compute, gk_r* m, gk_r* v,
                                  const float* grad, double lr, int langkah_t, int total,
                                  double weight_decay = 0.0,
                                  double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8) {
    double koreksi_bias1 = 1.0 - std::pow(beta1, langkah_t);
    double koreksi_bias2 = 1.0 - std::pow(beta2, langkah_t);
    gk_adam_step_master<<<gk_grid1d(total, 256), 256>>>(val_master, val_compute, m, v, grad, lr, beta1, beta2, eps, koreksi_bias1, koreksi_bias2, weight_decay, total);
}
// Versi full-double (khusus W_out, GpuParamD -- gak ada working copy terpisah).
__global__ void gk_adam_step_dd(gk_r* val, gk_r* m, gk_r* v, const gk_r* grad,
                                 double lr, double beta1, double beta2, double eps,
                                 double koreksi_bias1, double koreksi_bias2,
                                 double weight_decay, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        double g = static_cast<double>(grad[idx]);
        double mm = beta1 * static_cast<double>(m[idx]) + (1.0 - beta1) * g;
        double vv = beta2 * static_cast<double>(v[idx]) + (1.0 - beta2) * g * g;
        m[idx] = static_cast<gk_r>(mm);
        v[idx] = static_cast<gk_r>(vv);
        double m_hat = mm / koreksi_bias1;
        double v_hat = vv / koreksi_bias2;
        double langkah_adam = m_hat / (sqrt(v_hat) + eps);
        double w = static_cast<double>(val[idx]);
        w -= lr * (langkah_adam + weight_decay * w);
        val[idx] = static_cast<gk_r>(w);
    }
}
inline void gpu_adam_step_dd(gk_r* val, gk_r* m, gk_r* v, const gk_r* grad,
                              double lr, int langkah_t, int total, double weight_decay = 0.0,
                              double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8) {
    double koreksi_bias1 = 1.0 - std::pow(beta1, langkah_t);
    double koreksi_bias2 = 1.0 - std::pow(beta2, langkah_t);
    gk_adam_step_dd<<<gk_grid1d(total, 256), 256>>>(val, m, v, grad, lr, beta1, beta2, eps, koreksi_bias1, koreksi_bias2, weight_decay, total);
}

// ============================================================================
// Gradient clipping (norma global) + learning rate warmup -- BUKAN soal
// presisi numerik (4 upaya sebelumnya udah nutup celah presisi yang bisa
// ditutup, chaos-nya tetap ada) -- ini teknik STABILITAS TRAINING standar
// yang dipakai SEMUA framework produksi (termasuk yang ngelatih Gemma2/Qwen)
// tapi belum pernah dicoba di AliceBrain sama sekali. Riset (WebSearch,
// arXiv:2408.05148 & terkait): "Learning rate warmup delays the onset of
// the regime where stability concerns grow rapidly by keeping the effective
// learning rate small until the preconditioner has partially converged" --
// PERSIS masalah AdaGrad langkah-pertama yang kebukti sensitif (~fungsi
// tangga lr*sign(grad)) di diagnostik sebelumnya. Gradient clipping nutup
// sisi lain: gradient EKSTREM (kebukti sampai 8+ di W_out) gak lagi bisa
// bikin update yang gede-gedean gak terkendali.
// ============================================================================
// Jumlah kuadrat dengan reduksi SHARED-MEMORY per blok, bukan atomicAdd per elemen.
//
// Versi lama melakukan satu atomicAdd ke SATU alamat double dari SETIAP thread. Untuk
// `emb_karakter.grad` itu 768.000 atomic ke alamat yang sama -- semuanya mengantre.
// Terukur: gpu_grad_norm 2,2 ms/panggilan, dan hitungan kasar 768.000 x ~2,5 ns
// memang mendarat di ~1,9 ms, jadi kontensi atomic itulah ongkosnya, bukan bandwidth
// (datanya cuma ~7 MB, yang di 360 GB/s cuma 0,02 ms).
//
// Sekarang tiap blok mereduksi bagiannya di shared memory lalu menyumbang SATU atomicAdd:
// 768.000 -> 3.000 atomic. Grid-stride loop dipakai supaya jumlah blok tidak meledak.
//
// CATATAN urutan penjumlahan: hasilnya tetap non-deterministik antar-run (urutan
// atomicAdd antar-blok bebas), sama seperti versi lama -- jadi ini tidak menambah
// sumber variasi baru.
#define SUMSQ_THREADS 256
template <typename T>
__device__ inline void sumsq_blok(const T* buf, double* total, int n) {
    __shared__ double s[SUMSQ_THREADS];
    int t = threadIdx.x;
    double akum = 0.0;
    for (int i = blockIdx.x * blockDim.x + t; i < n; i += blockDim.x * gridDim.x) {
        double v = static_cast<double>(buf[i]);
        akum += v * v;
    }
    s[t] = akum;
    __syncthreads();
    for (int langkah = SUMSQ_THREADS / 2; langkah > 0; langkah >>= 1) {
        if (t < langkah) s[t] += s[t + langkah];
        __syncthreads();
    }
    if (t == 0) atomicAdd(total, s[0]);
}
__global__ void gk_sumsq_f(const float* buf, double* total, int n) { sumsq_blok(buf, total, n); }
__global__ void gk_sumsq_d(const gk_r* buf, double* total, int n) { sumsq_blok(buf, total, n); }
__global__ void gk_scale_inplace_f(float* buf, float skala, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) buf[idx] *= skala;
}
__global__ void gk_scale_inplace_d(gk_r* buf, double skala, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) buf[idx] = static_cast<gk_r>(buf[idx] * skala);
}
// Jumlah blok dibatasi 256: dengan grid-stride loop, blok yang lebih banyak cuma
// menambah atomicAdd tanpa menambah paralelisme berguna.
static inline int gk_blok_sumsq(int n) {
    int b = (n + SUMSQ_THREADS - 1) / SUMSQ_THREADS;
    return b < 256 ? b : 256;
}
inline void gpu_sumsq_f(const float* buf, double* total, int n) { gk_sumsq_f<<<gk_blok_sumsq(n), SUMSQ_THREADS>>>(buf, total, n); }
inline void gpu_sumsq_d(const gk_r* buf, double* total, int n) { gk_sumsq_d<<<gk_blok_sumsq(n), SUMSQ_THREADS>>>(buf, total, n); }
inline void gpu_scale_inplace_f(float* buf, float skala, int n) { gk_scale_inplace_f<<<gk_grid1d(n, 256), 256>>>(buf, skala, n); }
inline void gpu_scale_inplace_d(gk_r* buf, double skala, int n) { gk_scale_inplace_d<<<gk_grid1d(n, 256), 256>>>(buf, skala, n); }

// --- Varian yang membaca faktor skala DARI DEVICE, bukan dari host ---
//
// Gradient clipping dulu wajib menarik norma ke host buat memutuskan perlu dipangkas
// atau tidak. `cudaMemcpy` D2H itu MEMBLOKIR: CPU berhenti sampai SELURUH antrean GPU
// selesai, tiap langkah optimizer. Diukur 2,3-2,4 ms/langkah -- 10,7% dari waktu per
// chunk sesudah kernel softmax/cross-entropy diperbaiki.
//
// Dengan varian ini keputusannya dihitung DI DEVICE (gk_hitung_skala_clip) dan faktornya
// dibaca langsung dari memori device, jadi tidak ada sinkronisasi sama sekali. Ongkosnya:
// kernel penskalaan sekarang SELALU diluncurkan walau tidak ada yang dipangkas (skala
// 1,0). Itu ~30 peluncuran kernel mungil per langkah -- jauh lebih murah daripada satu
// stall pipeline, dan langkah yang benar-benar terpangkas memang cuma ~1% (p99 grad norm
// 186 vs ambang 200, lihat probe_grad_norm.cu).
//
// Aritmetika gradientnya TIDAK berubah sedikit pun: faktor skalanya nilai yang sama,
// cuma jalurnya yang tidak lewat host.
__global__ void gk_hitung_skala_clip(const double* sumsq, double max_norm,
                                      float* skala_f, double* skala_d) {
    double norm = sqrt(*sumsq);
    double skala = (norm > max_norm && norm > 0.0) ? (max_norm / norm) : 1.0;
    *skala_d = skala;
    *skala_f = static_cast<float>(skala);
}
__global__ void gk_scale_inplace_f_dev(float* buf, const float* skala, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) buf[idx] *= *skala;
}
__global__ void gk_scale_inplace_d_dev(gk_r* buf, const double* skala, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) buf[idx] = static_cast<gk_r>(buf[idx] * *skala);
}
inline void gpu_scale_inplace_f_dev(float* buf, const float* skala, int n) {
    gk_scale_inplace_f_dev<<<gk_grid1d(n, 256), 256>>>(buf, skala, n);
}
inline void gpu_scale_inplace_d_dev(gk_r* buf, const double* skala, int n) {
    gk_scale_inplace_d_dev<<<gk_grid1d(n, 256), 256>>>(buf, skala, n);
}

// ============================================================================
// Utilitas kecil: nolkan buffer (persis nolkan_grad CPU), causal mask sekali
// bikin (dipakai berulang tiap step, gak di-upload ulang -- eliminasi
// ping-pong tambahan di luar W_out).
// ============================================================================
inline void gpu_zero(float* buf, int total) { GK_JAM("lain: zero");
    CUDA_CHECK(cudaMemset(buf, 0, sizeof(float) * static_cast<size_t>(total)));
}
inline void gpu_zero_d(gk_r* buf, int total) { GK_JAM("lain: zero_d");
    CUDA_CHECK(cudaMemset(buf, 0, sizeof(gk_r) * static_cast<size_t>(total)));
}

// ============================================================================
// Jalur "residual stream" presisi ganda -- dicoba SETELAH akumulasi-double-di-
// reduction (gk_matmul_backward_*, layernorm) TERBUKTI GAK CUKUP (trajectory
// masih nyimpang ~18%, gak berubah dari sebelum perbaikan itu). Diagnosis:
// bukan penjumlahannya yang kurang presisi, tapi NILAI X yang mengalir antar
// block (residual stream) itu sendiri udah kebawa pembulatan float32 dari
// SELURUH rantai operasi upstream (belasan matmul, softmax, layernorm per
// block) -- di titik itulah presisi hilang, jauh sebelum sampai ke W_out.
//
// Fix: nilai X di JALUR RESIDUAL (X0, X2 antar sub-layer, X_out antar block)
// disimpan & diakumulasi DOUBLE, TAPI cabang internal tiap block (Q/K/V,
// attention, FFN hidden) TETAP float -- cuma titik BACA (masuk ke layernorm)
// dan TULIS (residual add) yang nyebrang presisi. Ini jaga sebagian besar
// keuntungan kecepatan float (matmul terbesar & terbanyak tetap float) sambil
// nutup celah presisi di jalur yang paling sensitif.
// ============================================================================

// layer_norm_baris, versi INPUT double (dipakai baca X_in/X2 dari jalur
// residual) -- output (c, xhat, invstd) TETAP float, karena dipakai cabang
// internal (attention/FFN) yang tetap float. Akumulasi internal (mean/var)
// udah double dari perbaikan sebelumnya, sekarang tinggal terima input double
// juga (gak perlu diconvert-turunkan ke float dulu sebelum masuk sini).
// RMSNorm (A2, 27 Des 2026): bendera proses gk_norma_rms (diisi gpu_upload_model_from_cpu dari ModelTransformer::rms, berlaku
// untuk SEMUA norma: ln1, ln2, ln_akhir). rms -> tanpa rata-rata, tanpa beta, backward tanpa suku sum(dxhat).
inline bool gk_norma_rms = false;
__global__ void gk_layernorm_forward_din(const gk_r* a, const float* gamma, const float* beta,
                                          float* c, float* invstd_arr, float* xhat,
                                          int m, int n, float eps, int rms) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    double mean = 0.0;
    if (!rms) {
        for (int j = 0; j < n; ++j) mean += a[i * n + j];
        mean /= n;
    }
    double var = 0.0;
    for (int j = 0; j < n; ++j) { double d = a[i * n + j] - mean; var += d * d; }
    var /= n;
    double invstd = 1.0 / sqrt(var + static_cast<double>(eps));
    invstd_arr[i] = static_cast<float>(invstd);
    for (int j = 0; j < n; ++j) {
        double xh = (a[i * n + j] - mean) * invstd;
        xhat[i * n + j] = static_cast<float>(xh);
        c[i * n + j] = rms ? static_cast<float>(static_cast<double>(gamma[j]) * xh)
                           : static_cast<float>(static_cast<double>(gamma[j]) * xh + static_cast<double>(beta[j]));
    }
}
inline void gpu_layernorm_forward_din(const gk_r* a, const float* gamma, const float* beta,
                                       float* c, float* invstd_arr, float* xhat, int m, int n) { GK_JAM("lain: layernorm_forward_din");
#ifdef GK_LN_V2
    gk_ln_fwd_v2_luncur<gk_r, float>(a, gamma, beta, c, invstd_arr, xhat, m, n, gk_norma_rms); return;
#endif
    gk_layernorm_forward_din<<<gk_grid1d(m, 64), 64>>>(a, gamma, beta, c, invstd_arr, xhat, m, n, 1e-5f, gk_norma_rms);
}
// Backward layer_norm, versi OUTPUT (da) double -- dgamma/dbeta gak berubah
// (masih float, sisi parameter, udah terbukti sehat dari diagnosa sebelumnya).
__global__ void gk_layernorm_backward_da_dout(const float* dc, const float* gamma, const float* xhat,
                                               const float* invstd_arr, gk_r* da, int m, int n, int rms) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    double invstd = static_cast<double>(invstd_arr[i]);
    double sum_dxhat = 0.0, sum_dxhat_xhat = 0.0;
    for (int j = 0; j < n; ++j) {
        double dxh = static_cast<double>(dc[i * n + j]) * static_cast<double>(gamma[j]);
        sum_dxhat += dxh;
        sum_dxhat_xhat += dxh * static_cast<double>(xhat[i * n + j]);
    }
    if (rms) sum_dxhat = 0.0;
    for (int j = 0; j < n; ++j) {
        double dxh = static_cast<double>(dc[i * n + j]) * static_cast<double>(gamma[j]);
        da[i * n + j] = static_cast<gk_r>(da[i * n + j] + (invstd / n) * (n * dxh - sum_dxhat - static_cast<double>(xhat[i * n + j]) * sum_dxhat_xhat));
    }
}
inline void gpu_layernorm_backward_dout(const float* dc, const float* gamma, const float* xhat,
                                         const float* invstd_arr, gk_r* da, float* dgamma, float* dbeta,
                                         int m, int n) { GK_JAM("lain: layernorm_backward_dout");
#ifdef GK_LN_V2
    gk_ln_bwd_v2_luncur<float>(dc, gamma, xhat, invstd_arr, da, dgamma, dbeta, m, n, gk_norma_rms); return;
#endif
    gk_layernorm_backward_gamma_beta<<<gk_grid1d(n, 64), 64>>>(dc, xhat, dgamma, dbeta, m, n, gk_norma_rms);
    gk_layernorm_backward_da_dout<<<gk_grid1d(m, 64), 64>>>(dc, gamma, xhat, invstd_arr, da, m, n, gk_norma_rms);
}

// tambah residual "campuran": c(double) = a(double) + b(float) -- dipakai
// X2=X_in+attn_out dan X_out=X2+ff_out. Non-broadcast, 1-ke-1, gak butuh atomic.
__global__ void gk_add_mixed_forward(const gk_r* a, const float* b, gk_r* c, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) c[idx] = static_cast<gk_r>(static_cast<double>(a[idx]) + static_cast<double>(b[idx]));
}
__global__ void gk_add_mixed_backward(const gk_r* dc, gk_r* da, float* db, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) { da[idx] = static_cast<gk_r>(static_cast<double>(da[idx]) + static_cast<double>(dc[idx]));
                       db[idx] += static_cast<float>(dc[idx]); }
}
inline void gpu_add_mixed_forward(const gk_r* a, const float* b, gk_r* c, int total) { GK_JAM("lain: add_mixed_forward");
    gk_add_mixed_forward<<<gk_grid1d(total, 256), 256>>>(a, b, c, total);
}
inline void gpu_add_mixed_backward(const gk_r* dc, gk_r* da, float* db, int total) { GK_JAM("lain: add_mixed_backward");
    gk_add_mixed_backward<<<gk_grid1d(total, 256), 256>>>(dc, da, db, total);
}

// Embedding gabungan, versi output X double (titik awal jalur residual).
__global__ void gk_embed_forward_dout(const float* emb_karakter, const float* emb_posisi,
                                       const int* token_id, double* X, int panjang, int d_model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < panjang * d_model) {
        int t = idx / d_model, j = idx % d_model;
        X[idx] = static_cast<double>(emb_karakter[token_id[t] * d_model + j]) + static_cast<double>(emb_posisi[t * d_model + j]);
    }
}
__global__ void gk_embed_backward_din(const double* dX, const int* token_id,
                                       float* d_emb_karakter, float* d_emb_posisi,
                                       int panjang, int d_model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < panjang * d_model) {
        int t = idx / d_model, j = idx % d_model;
        atomicAdd(&d_emb_karakter[token_id[t] * d_model + j], static_cast<float>(dX[idx]));
        atomicAdd(&d_emb_posisi[t * d_model + j], static_cast<float>(dX[idx]));
    }
}
inline void gpu_embed_forward_dout(const float* emb_karakter, const float* emb_posisi,
                                    const int* token_id, double* X, int panjang, int d_model) {
    gk_embed_forward_dout<<<gk_grid1d(panjang * d_model, 256), 256>>>(emb_karakter, emb_posisi, token_id, X, panjang, d_model);
}
inline void gpu_embed_backward_din(const double* dX, const int* token_id,
                                    float* d_emb_karakter, float* d_emb_posisi, int panjang, int d_model) {
    gk_embed_backward_din<<<gk_grid1d(panjang * d_model, 256), 256>>>(dX, token_id, d_emb_karakter, d_emb_posisi, panjang, d_model);
}

// ============================================================================
// W_out FULL DOUBLE -- titik SATU-SATUNYA yang kebukti anomali lewat
// diagnostik (test_gpu_single_step.cu): gradient mentah cocok ~1e-6 relatif
// ke CPU, tapi parameter setelah 1 langkah adagrad meleset ~1.3%. 2 upaya
// perbaikan sebelumnya (akumulasi reduction double, jalur residual double)
// GAK ngefek ke trajectory -- dicoba lagi lebih terarah: W_out (val, grad,
// akumulasi adagrad) DAN X_norm_akhir yang masuk ke situ SEPENUHNYA double,
// mirip pendekatan Stage 5 (matmul_gpu_wout.hpp) dulu. Cross-entropy
// (logits/probs) TETAP float -- bukan operasi rawan cancellation (softmax
// numerator/denominator selalu positif), gak perlu double.
// ============================================================================
__global__ void gk_matmul_wout_forward(const double* a, const double* b, float* c, int m, int k, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m && j < n) {
        double s = 0.0;
        for (int p = 0; p < k; ++p) s += a[i * k + p] * b[p * n + j];
        c[i * n + j] = static_cast<float>(s);
    }
}
__global__ void gk_matmul_wout_backward_da(const float* dc, const double* b, double* da, int m, int k, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m && p < k) {
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += static_cast<double>(dc[i * n + j]) * b[p * n + j];
        da[i * k + p] += s;
    }
}
__global__ void gk_matmul_wout_backward_db(const double* a, const float* dc, double* db, int m, int k, int n) {
    int p = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < k && j < n) {
        double s = 0.0;
        for (int i = 0; i < m; ++i) s += a[i * k + p] * static_cast<double>(dc[i * n + j]);
        db[p * n + j] += s;
    }
}
inline void gpu_matmul_wout_forward(const double* a, const double* b, float* c, int m, int k, int n) {
    dim3 block(16, 16);
    gk_matmul_wout_forward<<<gk_grid2d(m, n, block), block>>>(a, b, c, m, k, n);
}
inline void gpu_matmul_wout_backward(const double* a, const double* b, const float* dc, double* da, double* db, int m, int k, int n) {
    dim3 block(16, 16);
    gk_matmul_wout_backward_da<<<gk_grid2d(m, k, block), block>>>(dc, b, da, m, k, n);
    gk_matmul_wout_backward_db<<<gk_grid2d(k, n, block), block>>>(a, dc, db, m, k, n);
}

// layer_norm_baris, versi INPUT double DAN OUTPUT double (khusus ln_akhir,
// satu-satunya layernorm yang langsung nyambung ke W_out double).
__global__ void gk_layernorm_forward_dd(const gk_r* a, const float* gamma, const float* beta,
                                         gk_r* c, float* invstd_arr, float* xhat,
                                         int m, int n, float eps, int rms) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    double mean = 0.0;
    if (!rms) {
        for (int j = 0; j < n; ++j) mean += a[i * n + j];
        mean /= n;
    }
    double var = 0.0;
    for (int j = 0; j < n; ++j) { double d = a[i * n + j] - mean; var += d * d; }
    var /= n;
    double invstd = 1.0 / sqrt(var + static_cast<double>(eps));
    invstd_arr[i] = static_cast<float>(invstd);
    for (int j = 0; j < n; ++j) {
        double xh = (a[i * n + j] - mean) * invstd;
        xhat[i * n + j] = static_cast<float>(xh);
        c[i * n + j] = rms ? static_cast<gk_r>(static_cast<double>(gamma[j]) * xh)
                           : static_cast<gk_r>(static_cast<double>(gamma[j]) * xh + static_cast<double>(beta[j]));
    }
}
__global__ void gk_layernorm_backward_gamma_beta_ddc(const gk_r* dc, const float* xhat,
                                                       float* dgamma, float* dbeta, int m, int n, int rms) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    double dg = 0.0, db = 0.0;
    for (int i = 0; i < m; ++i) {
        const double d = static_cast<double>(dc[i * n + j]);
        dg += d * static_cast<double>(xhat[i * n + j]);
        db += d;
    }
    dgamma[j] += static_cast<float>(dg);
    if (!rms) dbeta[j] += static_cast<float>(db);
}
__global__ void gk_layernorm_backward_da_dd(const gk_r* dc, const float* gamma, const float* xhat,
                                             const float* invstd_arr, gk_r* da, int m, int n, int rms) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    double invstd = static_cast<double>(invstd_arr[i]);
    double sum_dxhat = 0.0, sum_dxhat_xhat = 0.0;
    for (int j = 0; j < n; ++j) {
        double dxh = static_cast<double>(dc[i * n + j]) * static_cast<double>(gamma[j]);
        sum_dxhat += dxh;
        sum_dxhat_xhat += dxh * static_cast<double>(xhat[i * n + j]);
    }
    if (rms) sum_dxhat = 0.0;
    for (int j = 0; j < n; ++j) {
        double dxh = static_cast<double>(dc[i * n + j]) * static_cast<double>(gamma[j]);
        da[i * n + j] = static_cast<gk_r>(da[i * n + j] + (invstd / n) * (n * dxh - sum_dxhat - static_cast<double>(xhat[i * n + j]) * sum_dxhat_xhat));
    }
}
inline void gpu_layernorm_forward_dd(const gk_r* a, const float* gamma, const float* beta,
                                      gk_r* c, float* invstd_arr, float* xhat, int m, int n) { GK_JAM("lain: layernorm_forward_dd");
#ifdef GK_LN_V2
    gk_ln_fwd_v2_luncur<gk_r, gk_r>(a, gamma, beta, c, invstd_arr, xhat, m, n, gk_norma_rms); return;
#endif
    gk_layernorm_forward_dd<<<gk_grid1d(m, 64), 64>>>(a, gamma, beta, c, invstd_arr, xhat, m, n, 1e-5f, gk_norma_rms);
}
inline void gpu_layernorm_backward_dd(const gk_r* dc, const float* gamma, const float* xhat,
                                       const float* invstd_arr, gk_r* da, float* dgamma, float* dbeta,
                                       int m, int n) { GK_JAM("lain: layernorm_backward_dd");
#ifdef GK_LN_V2
    gk_ln_bwd_v2_luncur<gk_r>(dc, gamma, xhat, invstd_arr, da, dgamma, dbeta, m, n, gk_norma_rms); return;
#endif
    gk_layernorm_backward_gamma_beta_ddc<<<gk_grid1d(n, 64), 64>>>(dc, xhat, dgamma, dbeta, m, n, gk_norma_rms);
    gk_layernorm_backward_da_dd<<<gk_grid1d(m, 64), 64>>>(dc, gamma, xhat, invstd_arr, da, m, n, gk_norma_rms);
}

// AdaGrad SEPENUHNYA double (param, grad, akumulasi) -- khusus W_out.
__global__ void gk_adagrad_step_dd(gk_r* param, gk_r* akumulasi, const gk_r* grad, double lr, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        const double g = static_cast<double>(grad[idx]);
        const double a = static_cast<double>(akumulasi[idx]) + g * g;
        akumulasi[idx] = static_cast<gk_r>(a);
        param[idx] = static_cast<gk_r>(static_cast<double>(param[idx]) - lr * g / (sqrt(a) + 1e-8));
    }
}
inline void gpu_adagrad_step_dd(gk_r* param, gk_r* akumulasi, const gk_r* grad, double lr, int total) {
    gk_adagrad_step_dd<<<gk_grid1d(total, 256), 256>>>(param, akumulasi, grad, lr, total);
}

// ============================================================================
// WEIGHT TYING: proyeksi keluaran memakai `emb_karakter` (bentuk [vocab x
// d_model]) sebagai pengganti `W_out` ([d_model x vocab]) -- yaitu transposnya.
// Transposnya TIDAK dimaterialisasi: cukup indeks `emb[j*k+p]` alih-alih
// `b[p*n+j]`. Jadi tidak ada buffer transpos 512.000 elemen dan tidak ada
// kernel transpos tambahan per langkah.
//
// Akumulasi tetap DOUBLE -- lihat catatan di gk_matmul_forward: menurunkannya
// ke float sudah diuji dan memburukkan perplexity produksi 5,3%.
//
//   forward : c[i][j]    = sum_p x[i][p] * emb[j][p]
//   backward: dx[i][p]  += sum_j dc[i][j] * emb[j][p]
//             demb[j][p]+= sum_i dc[i][j] * x[i][p]
// `demb` menambah (+=) ke buffer gradien yang SAMA dengan jalur lookup
// embedding -- itulah inti weight tying: dua jalur, satu parameter.
// ============================================================================
// OPERAND TETAP DOUBLE -- percobaan menurunkannya ke float DIUJI & DITOLAK (21 Agu).
// Lihat catatan lengkap di RENCANA_PERBAIKAN.md: operand float memberi 1,33x di kernel
// ini, tapi run produksi penuh memburuk 2,2% (306,7 vs 300,1) dan memburuk di 9 dari 9
// epoch Ronde 2 dengan defisit yang MEMBESAR (0,4% -> 2,2%) -- pola regresi, bukan derau.
// 29 Sep 2026: kernel di bawah TIDAK lagi dipakai bawaan -- diganti versi df64 (emulasi double,
// galat ~1e-12) + register blocking, lihat "PROYEKSI TIED df64". Aktifkan lagi: -DGK_TIED_DOUBLE.
__global__ void gk_matmul_tied_forward(const double* x, const double* emb, float* c,
                                        int m, int k, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m && j < n) {
        double s = 0.0;
        for (int p = 0; p < k; ++p) s += x[i * k + p] * emb[j * k + p];
        c[i * n + j] = static_cast<float>(s);
    }
}
__global__ void gk_matmul_tied_backward_dx(const float* dc, const double* emb, double* dx,
                                            int m, int k, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m && p < k) {
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += static_cast<double>(dc[i * n + j]) * emb[j * k + p];
        dx[i * k + p] += s;
    }
}
__global__ void gk_matmul_tied_backward_demb(const double* x, const float* dc, double* demb,
                                              int m, int k, int n) {
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n && p < k) {
        double s = 0.0;
        for (int i = 0; i < m; ++i) s += static_cast<double>(dc[i * n + j]) * x[i * k + p];
        demb[j * k + p] += s;
    }
}
// Bertiling -- lihat catatan di gk_matmul_forward_tiled. Identik bit-per-bit
// dengan gk_matmul_tied_forward, 3,91x lebih cepat di bentuk produksi d160.
__global__ void gk_matmul_tied_forward_tiled(const double* __restrict__ x,
                                             const double* __restrict__ emb,
                                             float* __restrict__ c, int m, int k, int n) {
    __shared__ double sx[GK_TS][GK_TS];
    __shared__ double se[GK_TS][GK_TS];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int i = blockIdx.y * GK_TS + ty, j = blockIdx.x * GK_TS + tx;
    double s = 0.0;
    for (int p0 = 0; p0 < k; p0 += GK_TS) {
        const int pa = p0 + tx, pb = p0 + ty;
        sx[ty][tx] = (i < m && pa < k) ? x[(size_t)i * k + pa] : 0.0;
        se[tx][ty] = (j < n && pb < k) ? emb[(size_t)j * k + pb] : 0.0;
        __syncthreads();
        const int batas = (k - p0 < GK_TS) ? (k - p0) : GK_TS;
        for (int q = 0; q < batas; ++q) s += sx[ty][q] * se[tx][q];
        __syncthreads();
    }
    if (i < m && j < n) c[(size_t)i * n + j] = static_cast<float>(s);
}

// demb bertiling -- reduksi atas m, KEDUA operand strided di sumbu itu, jadi
// paling diuntungkan tiling. Identik bit-per-bit, 2,60x.
__global__ void gk_matmul_tied_backward_demb_tiled(const double* __restrict__ x,
                                                   const float* __restrict__ dc,
                                                   double* __restrict__ demb,
                                                   int m, int k, int n) {
    __shared__ double sdc[GK_TS][GK_TS];
    __shared__ double sx [GK_TS][GK_TS];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int j = blockIdx.y * GK_TS + ty, p = blockIdx.x * GK_TS + tx;
    double s = 0.0;
    for (int i0 = 0; i0 < m; i0 += GK_TS) {
        const int ia = i0 + tx, ib = i0 + ty;
        sdc[tx][ty] = (ia < m && j < n) ? static_cast<double>(dc[(size_t)ia * n + j]) : 0.0;
        sx [ty][tx] = (ib < m && p < k) ? x[(size_t)ib * k + p] : 0.0;
        __syncthreads();
        const int batas = (m - i0 < GK_TS) ? (m - i0) : GK_TS;
        for (int q = 0; q < batas; ++q) s += sdc[q][ty] * sx[q][tx];
        __syncthreads();
    }
    if (j < n && p < k) demb[(size_t)j * k + p] += s;
}

// SPLIT-K untuk dX -- kernel ini DULU jadi penyempitan terbesar di seluruh training.
//
// Diukur (engine_gpu/profil_langkah.cu, seq_len=128): backward menghabiskan 72% waktu
// per chunk, forward cuma 20%, padahal beban aritmetikanya setara. Sebabnya BUKAN
// lalu lintas memori melainkan PARALELISME -- bandingkan jumlah thread yang diluncurkan:
//     tied_forward       : m*n = 128*8000 = 1.024.000 thread, loop 96
//     tied_backward_demb : n*k = 8000*96  =   768.000 thread, loop 128
//     tied_backward_dx   : m*k = 128*96   =    12.288 thread, loop 8000   <-- kelaparan
// 12.288 thread = 384 warp, sementara RTX 3060 menampung 1.344 warp. GPU-nya menganggur
// sambil tiap thread menyeret loop serial 8.000 iterasi.
//
// Perbaikannya memecah reduksi atas j ke SPLIT_J blok, masing-masing menjumlahkan
// sepotong, lalu pass kedua menjumlahkan parsialnya. Thread naik SPLIT_J kali lipat.
//
// Partisinya TETAP dan penjumlahan akhirnya berurutan (bukan atomicAdd), jadi hasilnya
// DETERMINISTIK -- tidak menambah variasi antar-run seperti atomicAdd di backward
// embedding. Urutan penjumlahan memang berubah dibanding kernel lama, tapi akumulasinya
// double: bedanya ~1e-16 relatif, jauh di bawah presisi float32 yang dipakai buffer lain.
constexpr int SPLIT_J = 16;

__global__ void gk_matmul_tied_backward_dx_partial(const float* dc, const double* emb,
                                                    double* parsial, int m, int k, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int s = blockIdx.z;                       // potongan j ke berapa
    if (i >= m || p >= k) return;
    int per = (n + SPLIT_J - 1) / SPLIT_J;
    int j0 = s * per, j1 = min(n, j0 + per);
    double acc = 0.0;
    for (int j = j0; j < j1; ++j) acc += static_cast<double>(dc[i * n + j]) * emb[j * k + p];
    parsial[(size_t)s * m * k + (size_t)i * k + p] = acc;
}
__global__ void gk_reduksi_parsial_dx(const gk_r* parsial, gk_r* dx, int m, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * k) return;
    double acc = 0.0;
    for (int s = 0; s < SPLIT_J; ++s) acc += static_cast<double>(parsial[(size_t)s * m * k + idx]);
    dx[idx] = static_cast<gk_r>(dx[idx] + acc);   // += , sama seperti kernel lama
}

// ============================================================================
// PROYEKSI TIED "df64" (29 Sep 2026) -- emulasi double lewat pasangan float + register blocking.
//
// Latar: FP64 di RTX 3060 = 1/64 FP32, dan dua percobaan menurunkan presisi di sini KALAH
// (19 Agu akumulator float -5,3%, 21 Agu operand float -2,2% -- RENCANA_PERBAIKAN.md). df64
// TIDAK menurunkan presisi secara berarti: tiap operand double dipecah hi+lo (~48 bit),
// perkalian two-prod (fmaf), penjumlahan two-sum. Diukur (engine_gpu/probe_df64.cu, m=1024
// k=116 n=8000): galat relatif demb 1e-12, dx 2e-13; logit float identik kecuali 20 dari 8,2 jt
// sel beda 1 ulp. Itu ~5 orde di bawah derau atomicAdd yang sudah ada antar-run.
// Kecepatan fwd+bwd 64,3 -> 23,4 ms (2,74x); sebagian besar dari register blocking (4x4 per
// thread), bukan dari df64 saja. Kernel double lama tetap tersedia: kompilasi -DGK_TIED_DOUBLE.
// ============================================================================
// ---- df64 primitif ----
__device__ __forceinline__ void df_pecah(double d, float& hi, float& lo) {
    hi = static_cast<float>(d); lo = static_cast<float>(d - static_cast<double>(hi));
}
// (s_hi, s_lo) += a*b dengan a=(ah,al), b=(bh,bl). s_lo mengumpulkan galat tanpa renormalisasi
// tiap langkah; renormalisasi di akhir. Galat relatif ~2^-44 untuk k ~ 100-1000 suku.
#ifdef GK_KEPALA_F32
// UJI 22 Des 2026: kepala keluaran dgn akumulator & operand FP32 biasa (bagian lo diabaikan).
__device__ __forceinline__ void df_fma(float ah, float, float bh, float, float& s_hi, float&) { s_hi = fmaf(ah, bh, s_hi); }
__device__ __forceinline__ void df_fma_bf(float ah, float, float b, float& s_hi, float&) { s_hi = fmaf(ah, b, s_hi); }
#else
__device__ __forceinline__ void df_fma(float ah, float al, float bh, float bl, float& s_hi, float& s_lo) {
    float p = ah * bh;
    float e = fmaf(ah, bh, -p);          // galat eksak perkalian hi*hi
    e = fmaf(ah, bl, e);
    e = fmaf(al, bh, e);
    float t = s_hi + p;                  // two-sum(s_hi, p)
    float bb = t - s_hi;
    float te = (s_hi - (t - bb)) + (p - bb);
    s_hi = t;
    s_lo += te + e;
}
// Sama, tapi b float murni (dc sudah float di produksi -- tak ada bagian lo).
__device__ __forceinline__ void df_fma_bf(float ah, float al, float b, float& s_hi, float& s_lo) {
    float p = ah * b;
    float e = fmaf(ah, b, -p);
    e = fmaf(al, b, e);
    float t = s_hi + p;
    float bb = t - s_hi;
    float te = (s_hi - (t - bb)) + (p - bb);
    s_hi = t;
    s_lo += te + e;
}
#endif

// ---- versi 3: REGISTER BLOCKING. Blok 16x16 thread menghitung ubin 64x64; tiap thread 4x4
// keluaran dengan langkah 16 (baris = basis + ty + 16r, kolom = basis + tx + 16c) supaya baca
// shared bebas konflik & tulis global coalesced. Ubin reduksi 16.
#define GK_RB 4
#define GK_UB (GK_TS * GK_RB)   // 64
__global__ void gk_tied_fwd_df64(const gk_r* __restrict__ x, const gk_r* __restrict__ emb,
                                 float* __restrict__ c, int m, int k, int n,
                                 const float* __restrict__ bias = nullptr) {
    __shared__ float Xh[GK_TS][GK_UB + 1], Xl[GK_TS][GK_UB + 1];   // [p][i]
    __shared__ float Eh[GK_TS][GK_UB + 1], El[GK_TS][GK_UB + 1];   // [p][j]
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * GK_TS + tx;
    const int ib = blockIdx.y * GK_UB, jb = blockIdx.x * GK_UB;
    float sh[GK_RB][GK_RB] = {}, sl[GK_RB][GK_RB] = {};
    for (int p0 = 0; p0 < k; p0 += GK_TS) {
        // 64 baris x 16 kolom per matriks = 1024 elemen, 256 thread x 4. Kolom (p) tercepat -> coalesced.
        for (int t = tid; t < GK_UB * GK_TS; t += GK_TS * GK_TS) {
            int r = t / GK_TS, q = t % GK_TS;
            float h, l;
            df_pecah((ib + r < m && p0 + q < k) ? x[(size_t)(ib + r) * k + p0 + q] : 0.0, h, l); Xh[q][r] = h; Xl[q][r] = l;
            df_pecah((jb + r < n && p0 + q < k) ? emb[(size_t)(jb + r) * k + p0 + q] : 0.0, h, l); Eh[q][r] = h; El[q][r] = l;
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < GK_TS; ++q) {
            float ah[GK_RB], al[GK_RB], bh[GK_RB], bl[GK_RB];
            #pragma unroll
            for (int r = 0; r < GK_RB; ++r) { ah[r] = Xh[q][ty + GK_TS * r]; al[r] = Xl[q][ty + GK_TS * r];
                                           bh[r] = Eh[q][tx + GK_TS * r]; bl[r] = El[q][tx + GK_TS * r]; }
            #pragma unroll
            for (int r = 0; r < GK_RB; ++r)
                #pragma unroll
                for (int s = 0; s < GK_RB; ++s) df_fma(ah[r], al[r], bh[s], bl[s], sh[r][s], sl[r][s]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < GK_RB; ++r) {
        int i = ib + ty + GK_TS * r;
        #pragma unroll
        for (int s = 0; s < GK_RB; ++s) { int j = jb + tx + GK_TS * s; if (i < m && j < n) { float v = sh[r][s] + sl[r][s]; if (bias) v = v + bias[j]; c[(size_t)i * n + j] = v; } }
    }
}
// demb[j][p] += sum_i dc[i][j] * x[i][p]
__global__ void gk_tied_demb_df64(const gk_r* __restrict__ x, const float* __restrict__ dc,
                                  gk_r* __restrict__ demb, int m, int k, int n) {
    __shared__ float D[GK_TS][GK_UB + 1];                        // [i][j]
    __shared__ float Xh[GK_TS][GK_UB + 1], Xl[GK_TS][GK_UB + 1];    // [i][p]
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * GK_TS + tx;
    const int jb = blockIdx.y * GK_UB, pb = blockIdx.x * GK_UB;
    float sh[GK_RB][GK_RB] = {}, sl[GK_RB][GK_RB] = {};
    for (int i0 = 0; i0 < m; i0 += GK_TS) {
        for (int t = tid; t < GK_UB * GK_TS; t += GK_TS * GK_TS) {
            int q = t / GK_UB, r = t % GK_UB;                       // r (kolom j / p) tercepat -> coalesced
            D[q][r] = (i0 + q < m && jb + r < n) ? dc[(size_t)(i0 + q) * n + jb + r] : 0.f;
            float h, l;
            df_pecah((i0 + q < m && pb + r < k) ? x[(size_t)(i0 + q) * k + pb + r] : 0.0, h, l); Xh[q][r] = h; Xl[q][r] = l;
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < GK_TS; ++q) {
            float d[GK_RB], ah[GK_RB], al[GK_RB];
            #pragma unroll
            for (int r = 0; r < GK_RB; ++r) { d[r] = D[q][ty + GK_TS * r]; ah[r] = Xh[q][tx + GK_TS * r]; al[r] = Xl[q][tx + GK_TS * r]; }
            #pragma unroll
            for (int r = 0; r < GK_RB; ++r)
                #pragma unroll
                for (int s = 0; s < GK_RB; ++s) df_fma_bf(ah[s], al[s], d[r], sh[r][s], sl[r][s]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < GK_RB; ++r) {
        int j = jb + ty + GK_TS * r;
        #pragma unroll
        for (int s = 0; s < GK_RB; ++s) { int p = pb + tx + GK_TS * s; if (j < n && p < k) demb[(size_t)j * k + p] = static_cast<gk_r>(demb[(size_t)j * k + p] + ((double)sh[r][s] + (double)sl[r][s])); }
    }
}
// parsial[s][i][p] = sum_{j di potongan s} dc[i][j] * emb[j][p]
__global__ void gk_tied_dx_parsial_df64(const float* __restrict__ dc, const gk_r* __restrict__ emb,
                                        gk_r* __restrict__ parsial, int m, int k, int n) {
    __shared__ float D[GK_TS][GK_UB + 1];                        // [j][i]
    __shared__ float Eh[GK_TS][GK_UB + 1], El[GK_TS][GK_UB + 1];    // [j][p]
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * GK_TS + tx;
    const int ib = blockIdx.y * GK_UB, pb = blockIdx.x * GK_UB, sp = blockIdx.z;
    const int per = (n + SPLIT_J - 1) / SPLIT_J;
    const int j_awal = sp * per, j_akhir = min(n, j_awal + per);
    float sh[GK_RB][GK_RB] = {}, sl[GK_RB][GK_RB] = {};
    for (int j0 = j_awal; j0 < j_akhir; j0 += GK_TS) {
        for (int t = tid; t < GK_UB * GK_TS; t += GK_TS * GK_TS) {
            int r = t / GK_TS, q = t % GK_TS;                 // dc: j (q) tercepat
            D[q][r] = (ib + r < m && j0 + q < j_akhir) ? dc[(size_t)(ib + r) * n + j0 + q] : 0.f;
            int q2 = t / GK_UB, r2 = t % GK_UB;                     // emb: p (r2) tercepat
            float h, l;
            df_pecah((j0 + q2 < j_akhir && pb + r2 < k) ? emb[(size_t)(j0 + q2) * k + pb + r2] : 0.0, h, l);
            Eh[q2][r2] = h; El[q2][r2] = l;
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < GK_TS; ++q) {
            float d[GK_RB], bh[GK_RB], bl[GK_RB];
            #pragma unroll
            for (int r = 0; r < GK_RB; ++r) { d[r] = D[q][ty + GK_TS * r]; bh[r] = Eh[q][tx + GK_TS * r]; bl[r] = El[q][tx + GK_TS * r]; }
            #pragma unroll
            for (int r = 0; r < GK_RB; ++r)
                #pragma unroll
                for (int s = 0; s < GK_RB; ++s) df_fma_bf(bh[s], bl[s], d[r], sh[r][s], sl[r][s]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < GK_RB; ++r) {
        int i = ib + ty + GK_TS * r;
        #pragma unroll
        for (int s = 0; s < GK_RB; ++s) { int p = pb + tx + GK_TS * s;
            if (i < m && p < k) parsial[(size_t)sp * m * k + (size_t)i * k + p] = static_cast<gk_r>((double)sh[r][s] + (double)sl[r][s]); }
    }
}
inline dim3 gk_grid_ub(int baris, int kolom) { return dim3((kolom + GK_UB - 1) / GK_UB, (baris + GK_UB - 1) / GK_UB); }


inline void gpu_matmul_tied_forward(const gk_r* x, const gk_r* emb, float* c, int m, int k, int n) {
    dim3 block(GK_TS, GK_TS);
#if defined(GK_NAIF)
    gk_matmul_tied_forward<<<gk_grid2d(m, n, block), block>>>(x, emb, c, m, k, n);
#elif defined(GK_TIED_DOUBLE)
    gk_matmul_tied_forward_tiled<<<gk_grid2d(m, n, block), block>>>(x, emb, c, m, k, n);
#else
    gk_tied_fwd_df64<<<gk_grid_ub(m, n), block>>>(x, emb, c, m, k, n);
#endif
}
#if defined(GK_SIMPAN_F32) && defined(GK_MM_F32)
// K2 (23 Des 2026): definisi di gpu_kepala_lebur.cuh (sesudah gpu_mm_df64.cuh); dx_parsial tak dipakai.
inline void gpu_kepala_bwd_mm(const float* x, const float* emb, const float* dc, float* dx, float* demb, int m, int k, int n);
#endif
inline void gpu_matmul_tied_backward(const gk_r* x, const gk_r* emb, const float* dc,
                                      gk_r* dx, gk_r* demb, gk_r* dx_parsial,
                                      int m, int k, int n) {
    GK_JAM("kepala bwd (dx+demb)");
#if defined(GK_SIMPAN_F32) && defined(GK_MM_F32)
    (void)dx_parsial;
    gpu_kepala_bwd_mm(x, emb, dc, dx, demb, m, k, n);
    return;
#endif
    dim3 block(16, 16);
#if defined(GK_NAIF) || defined(GK_TIED_DOUBLE)
    dim3 grid_dx = gk_grid2d(m, k, block);
    grid_dx.z = SPLIT_J;
    gk_matmul_tied_backward_dx_partial<<<grid_dx, block>>>(dc, emb, dx_parsial, m, k, n);
#else
    dim3 grid_dx = gk_grid_ub(m, k);
    grid_dx.z = SPLIT_J;
    gk_tied_dx_parsial_df64<<<grid_dx, block>>>(dc, emb, dx_parsial, m, k, n);
#endif
    gk_reduksi_parsial_dx<<<gk_grid1d(m * k, 256), 256>>>(dx_parsial, dx, m, k);
#if defined(GK_NAIF)
    gk_matmul_tied_backward_demb<<<gk_grid2d(n, k, block), block>>>(x, dc, demb, m, k, n);
#elif defined(GK_TIED_DOUBLE)
    gk_matmul_tied_backward_demb_tiled<<<gk_grid2d(n, k, block), block>>>(x, dc, demb, m, k, n);
#else
    gk_tied_demb_df64<<<gk_grid_ub(n, k), block>>>(x, dc, demb, m, k, n);
#endif
}

// Embedding versi `emb_karakter` DOUBLE (karena sekarang merangkap proyeksi
// keluaran, presisinya mengikuti bekas `W_out` yang memang double).
// `emb_posisi` tetap float -- dia tidak ikut tertaut.
__global__ void gk_embed_forward_tied(const double* emb_karakter, const float* emb_posisi,
                                       const int* token_id, double* X, int panjang, int d_model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < panjang * d_model) {
        int t = idx / d_model, j = idx % d_model;
        X[idx] = emb_karakter[token_id[t] * d_model + j] + static_cast<double>(emb_posisi[t * d_model + j]);
    }
}
__global__ void gk_embed_backward_tied(const double* dX, const int* token_id,
                                        double* d_emb_karakter, float* d_emb_posisi,
                                        int panjang, int d_model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < panjang * d_model) {
        int t = idx / d_model, j = idx % d_model;
        atomicAdd(&d_emb_karakter[token_id[t] * d_model + j], dX[idx]);
        atomicAdd(&d_emb_posisi[t * d_model + j], static_cast<float>(dX[idx]));
    }
}
inline void gpu_embed_forward_tied(const double* emb_karakter, const float* emb_posisi,
                                    const int* token_id, double* X, int panjang, int d_model) {
    gk_embed_forward_tied<<<gk_grid1d(panjang * d_model, 256), 256>>>(emb_karakter, emb_posisi, token_id, X, panjang, d_model);
}
inline void gpu_embed_backward_tied(const double* dX, const int* token_id,
                                     double* d_emb_karakter, float* d_emb_posisi, int panjang, int d_model) {
    gk_embed_backward_tied<<<gk_grid1d(panjang * d_model, 256), 256>>>(dX, token_id, d_emb_karakter, d_emb_posisi, panjang, d_model);
}

// ============================================================================
// BATCH PARALEL (29 Sep 2026, audit program). Sebelumnya tiap langkah memproses SATU urutan
// 64 token; operasi baris (layernorm, proyeksi, FFN, logit, CE) kini dijalankan atas
// n_seq*T baris sekaligus. Dua hal yang BERGANTUNG pada posisi-dalam-urutan butuh kernel
// sendiri: embedding posisi (posisi = baris % T) dan masker kausal (baris masker = baris % T).
// Untuk n_seq = 1 keduanya identik secara aritmetika dengan kernel lama.
// ============================================================================
__global__ void gk_add_mask_batched_forward(const float* a, const float* mask, float* c, int rows, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * T) {
        int i = idx / T, j = idx % T;
        c[idx] = a[idx] + mask[(i % T) * T + j];
    }
}
// masker tak punya parameter -> gradiennya tidak ditampung (versi lama menulis ke "sink")
__global__ void gk_add_mask_batched_backward(const float* dc, float* da, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) da[idx] += dc[idx];
}
inline void gpu_add_mask_batched_forward(const float* a, const float* mask, float* c, int rows, int T) { GK_JAM("lain: add_mask_batched_forward");
    gk_add_mask_batched_forward<<<gk_grid1d(rows * T, 256), 256>>>(a, mask, c, rows, T);
}
inline void gpu_add_mask_batched_backward(const float* dc, float* da, int total) { GK_JAM("lain: add_mask_batched_backward");
    gk_add_mask_batched_backward<<<gk_grid1d(total, 256), 256>>>(dc, da, total);
}
__global__ void gk_embed_forward_tied_rows(const gk_r* emb_karakter, const float* emb_posisi,
                                            const int* token_id, gk_r* X, int rows, int T, int d_model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * d_model) {
        int r = idx / d_model, j = idx % d_model, t = r % T;
        X[idx] = static_cast<gk_r>(static_cast<double>(emb_karakter[token_id[r] * d_model + j]) + static_cast<double>(emb_posisi[t * d_model + j]));
    }
}
__global__ void gk_embed_backward_tied_rows(const gk_r* dX, const int* token_id,
                                             gk_r* d_emb_karakter, float* d_emb_posisi,
                                             int rows, int T, int d_model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * d_model) {
        int r = idx / d_model, j = idx % d_model, t = r % T;
        atomicAdd(&d_emb_karakter[token_id[r] * d_model + j], dX[idx]);
        atomicAdd(&d_emb_posisi[t * d_model + j], static_cast<float>(dX[idx]));
    }
}
inline void gpu_embed_forward_tied_rows(const gk_r* emb_karakter, const float* emb_posisi,
                                         const int* token_id, gk_r* X, int rows, int T, int d_model) { GK_JAM("lain: embed_forward_tied_rows");
    gk_embed_forward_tied_rows<<<gk_grid1d(rows * d_model, 256), 256>>>(emb_karakter, emb_posisi, token_id, X, rows, T, d_model);
}
inline void gpu_embed_backward_tied_rows(const gk_r* dX, const int* token_id, gk_r* d_emb_karakter,
                                          float* d_emb_posisi, int rows, int T, int d_model) { GK_JAM("lain: embed_backward_tied_rows");
    gk_embed_backward_tied_rows<<<gk_grid1d(rows * d_model, 256), 256>>>(dX, token_id, d_emb_karakter, d_emb_posisi, rows, T, d_model);
}

__global__ void gk_causal_mask(float* m, int seq_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < seq_len * seq_len) {
        int i = idx / seq_len, j = idx % seq_len;
        m[idx] = (j > i) ? -1e9f : 0.0f;
    }
}
inline void gpu_buat_causal_mask(float* m, int seq_len) {
    gk_causal_mask<<<gk_grid1d(seq_len * seq_len, 256), 256>>>(m, seq_len);
}

// ===================================================================================
// OPERASI SEMANTIK -- versi GPU dari engine/semantik_ops.hpp
// ===================================================================================
//
// KENAPA ADA
// ----------
// Uji 14 Sep 2026 (HASIL_EKSPERIMEN.md 2f): yang mengikat tugas "hubungkan dua teks"
// ternyata OBJEKTIF, bukan kapasitas -- mengganti loss jadi contrastive menaikkan akurasi
// 34,0% -> 49,5% di model identik, sementara parameter 4x lipat memberi nol.
//
// Port CPU-nya (`latih_semantik.cpp`) sudah terverifikasi bagian demi bagian: gradient
// check 5/5, pembacaan data cocok, penilaian terbukti benar (akurasi latih 53% -> 71%).
// Yang TIDAK bisa diselesaikan di CPU adalah verifikasi akhirnya: di 2.000 blok kedua
// implementasi sama-sama overfitting, sehingga yang menentukan hasil bukan kebenaran
// melainkan perbedaan regularisasi. Perbandingan yang sah butuh 200.000 blok, dan jalur
// CPU perlu BERHARI-HARI untuk itu (2.000 blok saja 20 menit).
//
// Jadi kernel-kernel ini bukan optimasi kecepatan -- ia PRASYARAT VERIFIKASI.
//
// PRESISI
// -------
// Reduksi memakai akumulator double meski buffer-nya float, mengikuti pola
// gk_layernorm_forward. Alasannya sama: penjumlahan panjang di float kehilangan digit
// rendah, dan di sini hasilnya masuk ke normalisasi yang membagi dengan akar jumlah
// kuadrat -- galat di situ merambat ke seluruh vektor kalimat.

// Rerata atas `isi` baris pertama dari (T, d). Keluaran (1, d).
// Satu thread per dimensi keluaran -- tiap thread menulis SATU elemen yang unik, jadi
// tidak perlu atomic dan tidak ada balapan tulis.
__global__ void gk_meanpool_forward(const float* x, float* out, int T, int d, int isi) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;
    double s = 0.0;
    for (int i = 0; i < isi; ++i) s += static_cast<double>(x[i * d + j]);
    out[j] = static_cast<float>(s / isi);
}

// Backward rerata: tiap baris i < isi menerima bagian yang SAMA.
// Baris >= isi (padding) TIDAK menerima apa pun -- itulah yang membuat posisi padding
// tidak ikut dipelajari. Kalau bagian ini salah, gejalanya halus: model tetap belajar,
// tapi ikut memodelkan panjang kalimat sebagai sinyal.
__global__ void gk_meanpool_backward(const float* dout, float* dx, int T, int d, int isi) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= isi * d) return;
    int j = idx % d;
    dx[idx] += dout[j] / isi;          // idx = i*d + j, i < isi
}

// Normalisasi L2 satu baris (1, d) -> (1, d) panjang 1.
// Dijalankan SATU thread: d di proyek ini ~116-512, jadi biayanya jauh di bawah ongkos
// peluncuran kernel itu sendiri. Menulisnya sebagai reduksi paralel akan menambah
// kerumitan (dan permukaan bug) tanpa keuntungan terukur.
__global__ void gk_l2norm_forward(const float* v, float* out, float* norma_out,
                                   int d, float eps) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    double kuadrat = 0.0;
    for (int j = 0; j < d; ++j) kuadrat += static_cast<double>(v[j]) * static_cast<double>(v[j]);
    double norma = sqrt(kuadrat) + static_cast<double>(eps);
    norma_out[0] = static_cast<float>(norma);
    for (int j = 0; j < d; ++j) out[j] = static_cast<float>(static_cast<double>(v[j]) / norma);
}

// Backward normalisasi L2:  dv = (g - out * (g . out)) / ||v||
// Suku kedua membuang komponen gradient yang searah vektornya sendiri -- memang harus,
// karena mengubah PANJANG v tidak mengubah keluaran sama sekali.
__global__ void gk_l2norm_backward(const float* dout, const float* out, const float* norma,
                                    float* dv, int d) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    double g_dot_out = 0.0;
    for (int j = 0; j < d; ++j)
        g_dot_out += static_cast<double>(dout[j]) * static_cast<double>(out[j]);
    double n = static_cast<double>(norma[0]);
    for (int j = 0; j < d; ++j) {
        double g = static_cast<double>(dout[j]);
        dv[j] += static_cast<float>((g - static_cast<double>(out[j]) * g_dot_out) / n);
    }
}

#include "gpu_mm_df64.cuh"
#include "gpu_kepala_lebur.cuh"
