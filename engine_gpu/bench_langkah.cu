// Ukur waktu SATU langkah training produksi (22 Des 2026, optimasi engine tahap 1).
// Meniru train_gpu.cu jalur batch persis: gpu_forward_batch (B urutan x seq_len) -> gpu_backward ->
// gpu_scale_all_grad(1/B) -> gpu_clip_grad_norm -> gpu_adam_step_model. Token acak (biaya kernel tak
// bergantung isi). Model diinisialisasi init lama; hanya waktu yang diukur, bukan loss.
// Pakai: ./bench_langkah.exe <d_model> <d_ff> <n_layer> [langkah=200] [batch=16] [n_head=4] [ln|rms] [relu|swiglu] [emb|rope] [adam|muon]
//   muon (A5): Muon utk matriks blok (NS tensor core FP16), Adam utk sisanya.
//   rope (A4): RoPE di Q/K, emb_posisi nol & beku.
//   swiglu (A3): d_ff = lebar F per cabang (W_ff1 jadi d x 2F).
//   keluaran: ms/langkah alur (tanpa sinkronisasi tambahan) + rincian per tahap (dgn sinkronisasi).
#include <iostream>
#include <iomanip>
#include <random>
#include <chrono>
#include <vector>
#include "gpu_transformer.cuh"

using Jam = std::chrono::steady_clock;
static double ms(Jam::time_point a, Jam::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "pakai: bench_langkah.exe <d_model> <d_ff> <n_layer> [langkah] [batch] [n_head] [ln|rms] [relu|swiglu] [emb|rope] [adam|muon]\n"; return 1; }
    const int D = std::stoi(argv[1]), F = std::stoi(argv[2]), L = std::stoi(argv[3]);
    const int N = argc >= 5 ? std::stoi(argv[4]) : 200, B = argc >= 6 ? std::stoi(argv[5]) : 16;
    const int H = argc >= 7 ? std::stoi(argv[6]) : 4, T = 64, V = 8000;
    std::mt19937 rng(1337);
    // Rincian VRAM (25 Des 2026): cudaMemGetInfo per tahap. "terpakai" = total - bebas (termasuk konteks CUDA & proses lain).
    auto vram = [](const char* tahap) {
        static double awal = -1; size_t bebas, total; cudaFree(0); cudaMemGetInfo(&bebas, &total);
        const double pakai = (total - bebas) / 1048576.0;
        if (awal < 0) awal = pakai;
        std::cout << "  vram " << std::left << std::setw(26) << tahap << std::right << std::fixed << std::setprecision(1)
                  << pakai << " MiB terpakai (+" << pakai - awal << " sejak konteks)\n";
    };
    vram("konteks CUDA");
    ModelConfig cfg{V, L, D, H, F, T};
    const bool swiglu = argc >= 9 && std::string(argv[8]) == "swiglu";   // A3 (30 Des 2026): FFN SwiGLU
    const bool rope = argc >= 10 && std::string(argv[9]) == "rope";      // A4 (30 Des 2026): RoPE
    ModelTransformer cpu = buat_model(cfg, rng, swiglu, rope);
    gk_ffn_swiglu = swiglu;
    gk_rope = rope;
    gk_muon = argc >= 11 && std::string(argv[10]) == "muon";   // A5 (31 Des 2026)
    cpu.rms = argc >= 8 && std::string(argv[7]) == "rms";   // A2 (27 Des 2026): norma RMSNorm
    GpuModel m = buat_gpu_model(cfg, B);
    vram("model (emb, kepala, buffer)");
    for (int l = 0; l < L; ++l) m.blocks.push_back(buat_gpu_block(D, H, F, T, B));
    vram("+ blok");
    gpu_upload_model_from_cpu(m, cpu);

    std::vector<int> in(B * T), tg(B * T);
    std::uniform_int_distribution<int> tok(0, V - 1);
    auto isi = [&] { for (int i = 0; i < B * T; ++i) { in[i] = tok(rng); tg[i] = tok(rng); } };
    int t = 0;
    auto langkah = [&](double* w) {   // w != nullptr -> sinkronisasi & catat tiap tahap
        auto a0 = Jam::now();
        gpu_forward_batch(m, in.data(), tg.data(), B);
        if (w) { cudaDeviceSynchronize(); }
        auto a1 = Jam::now();
        gpu_backward(m, true);
        if (w) { cudaDeviceSynchronize(); }
        auto a2 = Jam::now();
        gpu_scale_all_grad(m, 1.0 / B);
#ifdef GK_TUNDA
        gpu_clip_grad_norm_tunda(m, 200.0);   // K4: sama dgn train_gpu.cu (tanpa sinkronisasi)
#else
        gpu_clip_grad_norm(m, 200.0);
#endif
        if (w) { cudaDeviceSynchronize(); }
        auto a3 = Jam::now();
        gpu_adam_step_model(m, 8e-4, ++t, 0.01);
        if (w) { cudaDeviceSynchronize(); }
        auto a4 = Jam::now();
        if (w) { w[0] += ms(a0, a1); w[1] += ms(a1, a2); w[2] += ms(a2, a3); w[3] += ms(a3, a4); }
    };
    isi();
#ifdef GK_TUNDA
    gpu_loss_tunda_mulai(m);   // K4: loss dijumlah di device seperti train_gpu.cu
#endif
    for (int i = 0; i < 20; ++i) langkah(nullptr);   // pemanasan
    cudaDeviceSynchronize();
    vram("sesudah pemanasan");
    // Biaya CPU meluncurkan satu langkah (25 Des 2026): GPU dikosongkan dulu, lalu ukur waktu host sampai semua kernel
    // satu langkah ter-antre. Jauh di bawah waktu langkah -> peluncuran tak menghambat (CUDA Graphs tak banyak menolong).
    double antre = 0;
    for (int i = 0; i < 50; ++i) {
        cudaDeviceSynchronize(); auto h0 = Jam::now(); langkah(nullptr); antre += ms(h0, Jam::now());
    }
    cudaDeviceSynchronize();
    antre /= 50;
    auto s0 = Jam::now();
    for (int i = 0; i < N; ++i) langkah(nullptr);
    cudaDeviceSynchronize();
    const double alur = ms(s0, Jam::now()) / N;
    double w[4] = {0, 0, 0, 0};
    for (int i = 0; i < N; ++i) langkah(w);
    const double tot = w[0] + w[1] + w[2] + w[3];
    std::cout << std::fixed << std::setprecision(2)
              << "bentuk d" << D << " ff" << F << " L" << L << " batch " << B << (cpu.rms ? " RMSNorm" : "") << (swiglu ? " SwiGLU" : "") << (rope ? " RoPE" : "") << (gk_muon ? " Muon" : "") << " | " << N << " langkah\n"
              << "  alur      : " << alur << " ms/langkah = " << (B * 1000.0 / alur) << " chunk/dtk\n"
              << "  rinci     : forward " << w[0] / N << " | backward " << w[1] / N << " | skala+clip " << w[2] / N
              << " | adam " << w[3] / N << " ms  (jumlah " << tot / N << ")\n"
              << "  antre CPU : " << antre << " ms/langkah (waktu host meluncurkan satu langkah)\n";
    return 0;
}
