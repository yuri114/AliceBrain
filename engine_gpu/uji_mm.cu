// Uji ketepatan & kecepatan matmul FP32 v2 (22 Des 2026). Bangun: -DGK_MM_F32 -DGK_MM_V2.
// Tiap pola akses pemanggil engine (forward, dA, dB, batch Q/K/V, K bersegmen, akumulasi, split-K) dihitung tiap konfigurasi ubin
// (0 = kernel lama gk_mm_df64 jalur FP32, 1-4 = v2) lalu dibandingkan dgn acuan DOUBLE di CPU (independen dari kode GPU).
// Pakai: ./uji_mm.exe [ulang_waktu=20]   (ulang_waktu 0 = hanya ketepatan)
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
#include <chrono>
#include "gpu_transformer.cuh"

struct Kasus { const char* nama; int m, n, K, batch; int sa_i, sa_q; long long sA; int sb_q, sb_j; long long sB; long long sC;
               bool akum; int segL; long long segA, segB; size_t nA, nB; };

static double acuan(const Kasus& k, const std::vector<float>& A, const std::vector<float>& B, const std::vector<float>& C0,
                    std::vector<double>& R) {
    R.assign((size_t)k.batch * k.sC, 0.0);
    auto off = [](int q, int s_q, int segL, long long seg) -> long long {
        if (segL <= 0) return (long long)q * s_q; int s = q / segL; return s * seg + (long long)(q - s * segL) * s_q; };
    double maks = 0;
    for (int z = 0; z < k.batch; ++z)
        #pragma omp parallel for reduction(max:maks)
        for (int i = 0; i < k.m; ++i)
            for (int j = 0; j < k.n; ++j) {
                double s = 0;
                for (int q = 0; q < k.K; ++q)
                    s += (double)A[z * k.sA + (size_t)i * k.sa_i + off(q, k.sa_q, k.segL, k.segA)] *
                         (double)B[z * k.sB + off(q, k.sb_q, k.segL, k.segB) + (size_t)j * k.sb_j];
                const size_t e = z * k.sC + (size_t)i * k.n + j;
                R[e] = (k.akum ? (double)C0[e] : 0.0) + s;
                maks = std::max(maks, std::fabs(R[e]));
            }
    return maks;
}

int main(int argc, char** argv) {
    const int ULANG = argc >= 2 ? std::atoi(argv[1]) : 20;
    setenv("GK_MM_KONFIG", "0", 1);   // konfig 0 = gpu_mm_df64 selalu ke kernel lama; konfig 1-4 dipanggil langsung
    const int R_ = 1024, D = 356, F = 1424, dh = 89, Z = 12;
    std::vector<Kasus> ks = {
        {"fwd  X*Wff1   1024x1424 K356", R_, F, D, 1, D, 1, 0, F, 1, 0, 0, false, 0, 0, 0, (size_t)R_ * D, (size_t)D * F},
        {"dA   dC*W^T   1024x356 K1424", R_, D, F, 1, F, 1, 0, 1, F, 0, 0, true, 0, 0, 0, (size_t)R_ * F, (size_t)D * F},
        {"dB   X^T*dC   356x1424 K1024", D, F, R_, 1, 1, D, 0, F, 1, 0, 0, true, 0, 0, 0, (size_t)R_ * D, (size_t)R_ * F},
        {"Wo   1024x356 K356         ", R_, D, D, 1, D, 1, 0, D, 1, 0, 0, false, 0, 0, 0, (size_t)R_ * D, (size_t)D * D},
        {"dWo  356x356 K1024 (split) ", D, D, R_, 1, 1, D, 0, D, 1, 0, 0, true, 0, 0, 0, (size_t)R_ * D, (size_t)R_ * D},
        {"QKV  z12 1024x89 K356      ", R_, dh, D, Z, D, 1, 0, dh, 1, (long long)D * dh, (long long)R_ * dh, false, 0, 0, 0,
         (size_t)R_ * D, (size_t)Z * D * dh},
        {"dX   seg 1024x356 K12x89   ", R_, D, Z * dh, 1, dh, 1, 0, 1, dh, 0, 0, true, dh, (long long)R_ * dh, (long long)D * dh,
         (size_t)Z * R_ * dh, (size_t)Z * D * dh},
    };
    for (auto& k : ks) if (k.sC == 0) k.sC = (long long)k.m * k.n;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    bool lolos = true;
    for (auto& k : ks) {
        std::vector<float> A(k.nA), B(k.nB), C0((size_t)k.batch * k.sC);
        for (auto& v : A) v = nd(rng); for (auto& v : B) v = nd(rng); for (auto& v : C0) v = nd(rng);
        std::vector<double> R; const double maks = acuan(k, A, B, C0, R);
        float *dA, *dB, *dC; CUDA_CHECK(cudaMalloc(&dA, 4 * A.size())); CUDA_CHECK(cudaMalloc(&dB, 4 * B.size()));
        CUDA_CHECK(cudaMalloc(&dC, 4 * C0.size()));
        CUDA_CHECK(cudaMemcpy(dA, A.data(), 4 * A.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B.data(), 4 * B.size(), cudaMemcpyHostToDevice));
        std::printf("%s |", k.nama);
        for (int cfg = 0; cfg <= 4; ++cfg) {
            auto jalan = [&] {
                if (cfg == 0) gpu_mm_df64(dA, k.sa_i, k.sa_q, k.sA, dB, k.sb_q, k.sb_j, k.sB, dC, k.sC, k.m, k.n, k.K, k.batch,
                                          k.akum, k.segL, k.segA, k.segB);
                else gpu_mm_f32_v2(cfg, dA, k.sa_i, k.sa_q, k.sA, dB, k.sb_q, k.sb_j, k.sB, dC, k.sC, k.m, k.n, k.K, k.batch,
                                   k.akum, k.segL, k.segA, k.segB);
            };
            CUDA_CHECK(cudaMemcpy(dC, C0.data(), 4 * C0.size(), cudaMemcpyHostToDevice));
            jalan(); CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> H(C0.size()); CUDA_CHECK(cudaMemcpy(H.data(), dC, 4 * H.size(), cudaMemcpyDeviceToHost));
            double galat = 0; for (size_t e = 0; e < H.size(); ++e) galat = std::max(galat, std::fabs(H[e] - R[e]));
            const double rel = galat / maks; if (!(rel < 1e-5)) lolos = false;
            double ms = 0;
            if (ULANG > 0) {
                cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
                jalan(); cudaEventRecord(e0);
                for (int u = 0; u < ULANG; ++u) jalan();
                cudaEventRecord(e1); cudaEventSynchronize(e1); float t; cudaEventElapsedTime(&t, e0, e1); ms = t / ULANG;
            }
            std::printf("  k%d %.1e %6.3fms", cfg, rel, ms);
        }
        std::printf("  | GFLOP %.2f\n", 2.0 * k.m * k.n * (double)k.K * k.batch / 1e9);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }
    std::printf("%s (batas galat relatif maks 1e-5 terhadap acuan double)\n", lolos ? "LOLOS" : "GAGAL");
    return lolos ? 0 : 1;
}
