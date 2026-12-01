// SKOR per pasangan, versi BATCH (16 Nov 2026, untuk diag_dosis.py). Keluaran SAMA dengan skor_sft_gpu.exe (satu baris per
// contoh: "<nll_nats> <n_token_balasan>"), tapi B contoh dihitung sekaligus lewat gpu_forward_batch + loss per baris.
// Dibuat karena diagnosis peringkat 1-dari-1.513 butuh ratusan ribu pasangan per checkpoint; skor_sft_gpu memproses satu-satu.
// Kesetaraan dgn skor_sft_gpu.exe diperiksa di jalankan_diag_dosis.ps1 sebelum dipakai.
//
// Pakai: skor_sft_gpu_batch.exe <ckpt.bin> <pasangan.bin> <keluar.txt> [batch=64]
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <random>
#include <iomanip>
#include <cstdint>
#include "gpu_transformer.cuh"

struct Contoh { uint16_t lp; std::vector<int> tok; };

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "pakai: skor_sft_gpu_batch.exe <ckpt.bin> <pasangan.bin> <keluar.txt> [batch=64]\n"; return 1; }
    const int B = (argc >= 5) ? std::stoi(argv[4]) : 64;
    std::mt19937 rng(1337);
    ModelConfig cfg{};
    ModelTransformer model_cpu;
    if (!muat_model(argv[1], cfg, model_cpu, rng)) { std::cerr << "gagal muat " << argv[1] << "\n"; return 1; }
    std::ifstream f(argv[2], std::ios::binary);
    if (!f) { std::cerr << "gagal buka " << argv[2] << "\n"; return 1; }
    char magic[8]; f.read(magic, 8);
    if (std::string(magic, 8) != "ALSFT001") { std::cerr << "bukan ALSFT001\n"; return 1; }
    uint32_t n; f.read(reinterpret_cast<char*>(&n), 4);
    std::vector<Contoh> data(n);
    for (auto& c : data) {
        uint16_t lt; f.read(reinterpret_cast<char*>(&c.lp), 2); f.read(reinterpret_cast<char*>(&lt), 2);
        c.tok.resize(lt);
        for (int j = 0; j < lt; ++j) { uint16_t v; f.read(reinterpret_cast<char*>(&v), 2); c.tok[j] = v; }
    }
    const int T = cfg.seq_len;
    GpuModel m = buat_gpu_model(cfg, B);
    for (int l = 0; l < cfg.n_layer; ++l) m.blocks.push_back(buat_gpu_block(cfg.d_model, cfg.n_head, cfg.d_ff, T, B));
    gpu_upload_model_from_cpu(m, model_cpu);

    std::ofstream out(argv[3]);
    out << std::setprecision(10);
    std::vector<int> in(B * T), tg(B * T), nr(B); std::vector<float> w(B * T), lb(B * T);
    double total = 0; long long n_total = 0;
    for (size_t mulai = 0; mulai < data.size(); mulai += B) {
        const int k = static_cast<int>(std::min<size_t>(B, data.size() - mulai));
        for (int b = 0; b < k; ++b) {
            const Contoh& c = data[mulai + b];
            const int L = static_cast<int>(c.tok.size());
            if (L > T + 1) { std::cerr << "contoh lebih panjang dari seq_len+1\n"; return 1; }
            nr[b] = 0;
            for (int j = 0; j < T; ++j) {
                in[b * T + j] = (j < L) ? c.tok[j] : 0;
                const bool ada = (j + 1 < L);
                tg[b * T + j] = ada ? c.tok[j + 1] : 0;
                w[b * T + j] = (ada && j + 1 >= c.lp) ? 1.f : 0.f;
                nr[b] += (w[b * T + j] != 0.f);
            }
        }
        gpu_forward_batch(m, in.data(), tg.data(), k, w.data(), lb.data());
        for (int b = 0; b < k; ++b) {
            double s = 0;
            for (int j = 0; j < T; ++j) s += lb[b * T + j];
            out << s << " " << nr[b] << "\n";
            total += s; n_total += nr[b];
        }
    }
    std::cout << "contoh: " << data.size() << " | rata nll per token balasan: " << std::fixed << std::setprecision(4)
              << total / std::max<long long>(1, n_total) << "\n";
    return 0;
}
