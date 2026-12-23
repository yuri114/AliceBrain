// Uji K3 (23 Des 2026): Adam terlebur lawan Adam per-parameter, dengan gradien IDENTIK & deterministik (bukan dari backward,
// yang memakai atomicAdd). Model init lama, 5 langkah Adam dgn gradien buatan (hash indeks, langkah, parameter), lalu bobot
// + state optimizer ditulis sebagai double. Bandingkan berkas antar-varian build:
//   -DGK_ADAM_PER_PARAM (jalur lama) | -DGK_ADAM_HITUNG_F64 (terlebur, hitung double) | bawaan (terlebur, hitung float)
// Pakai: ./uji_adam.exe <keluar.bin> [klip]   (klip=1: + gpu_scale_all_grad 1/16 & clip ambang 2,5, uji K4)
#include <iostream>
#include <fstream>
#include <random>
#include "gpu_transformer.cuh"

__global__ void gk_isi_grad(float* g, int n, unsigned salt, float skala) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned h = (unsigned)i * 2654435761u ^ salt; h ^= h >> 16; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
    g[i] = skala * ((h & 0xFFFFFF) / 8388608.0f - 1.0f);   // seragam [-skala, skala)
}
int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "pakai: uji_adam.exe <keluar.bin> [klip=0]\n"; return 1; }
    const bool klip = argc >= 3 && std::stoi(argv[2]) != 0;
    const int D = 356, F = 1424, L = 4, H = 4, T = 64, V = 8000;
    std::mt19937 rng(1337);
    ModelConfig cfg{V, L, D, H, F, T};
    ModelTransformer cpu = buat_model(cfg, rng);
    GpuModel m = buat_gpu_model(cfg, 1);
    for (int l = 0; l < L; ++l) m.blocks.push_back(buat_gpu_block(D, H, F, T, 1));
    gpu_upload_model_from_cpu(m, cpu);
    std::vector<std::pair<float*, int>> gr;
    gr.push_back({(float*)m.emb_karakter.grad, m.emb_karakter.size});
    auto t = [&](GpuParam& p) { gr.push_back({p.grad, p.size}); };
    t(m.emb_posisi); t(m.ln_akhir_g); t(m.ln_akhir_b); t(m.b_out);
    for (auto& b : m.blocks) {
        for (auto& p : b.Wq) t(p);
        for (auto& p : b.Wk) t(p);
        for (auto& p : b.Wv) t(p);
        t(b.Wo); t(b.Wff1); t(b.Wff2); t(b.ln1_g); t(b.ln1_b); t(b.ln2_g); t(b.ln2_b); t(b.bff1); t(b.bff2);
    }
    for (int s = 1; s <= 5; ++s) {
        for (size_t k = 0; k < gr.size(); ++k)
            gk_isi_grad<<<(gr[k].second + 255) / 256, 256>>>(gr[k].first, gr[k].second, 977u * s + 131u * (unsigned)k, 1e-2f * s);
        if (klip) {   // K4: skala rata-rata batch + clip (ambang 2,5 -> langkah 3..5 terpangkas)
            gpu_scale_all_grad(m, 1.0 / 16);
#ifdef GK_TUNDA
            gpu_clip_grad_norm_tunda(m, 2.5);
#else
            gpu_clip_grad_norm(m, 2.5);
#endif
        }
        gpu_adam_step_model(m, 1.2e-3, s, 0.01);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
#ifdef GK_TUNDA
    if (klip) { auto nv = gpu_ambil_norma(m); std::cout << "norma:"; for (double x : nv) std::cout << " " << x; std::cout << "\n"; }
#endif
    gpu_download_model_to_cpu(m, cpu);
    std::vector<double> w = ambil_bobot(cpu), opt;
    gpu_unduh_state_optimizer(m, opt);
    std::ofstream o(argv[1], std::ios::binary);
    long long nw = w.size(), no = opt.size();
    o.write((char*)&nw, 8); o.write((char*)w.data(), 8 * nw); o.write((char*)&no, 8); o.write((char*)opt.data(), 8 * no);
    std::cout << "ok " << nw << " bobot, " << no << " state -> " << argv[1] << "\n";
}
