// SKOR per pasangan (pesan -> balasan) untuk pemilihan balasan MMI (13 Okt 2026).
//
// KENAPA ADA
// ----------
// Uji bicara v17: kolam 8 calon lebih baik daripada calon pertama (encoder memilih nyambung 40% lawan 30%).
// MMI (Li dkk. 2016): pilih calon dengan skor log P(r|m) - lambda * log P(r) -- menghukum balasan GENERIK
// ("Wah, keren banget!") yang berpeluang tinggi untuk pesan apa pun. Alat ini menghitung bahan bakunya:
// untuk tiap contoh berkas ALSFT001 (keluaran buat_sft.exe), jumlah -log P token BALASAN (nats) + jumlah tokennya,
// dengan bentuk & masker IDENTIK dengan latih_sft_gpu (urutan [pesan\r\n][balasan\r\n] mulai posisi 0, bobot 1
// hanya bila target termasuk balasan).
//
// Pakai: skor_sft_gpu.exe <ckpt.bin> <pasangan.bin> <keluar.txt>
// Keluaran: satu baris per contoh, urutan sama dengan berkas: "<nll_nats> <n_token_balasan>".
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <random>
#include <iomanip>
#include <cstdint>
#include "gpu_transformer.cuh"
#include "gpu_berkas.cuh"

struct Contoh { uint16_t lp; std::vector<int> tok; };

static std::vector<Contoh> baca_sft(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "gagal buka " << path << "\n"; std::exit(1); }
    char magic[8]; f.read(magic, 8);
    if (std::string(magic, 8) != "ALSFT001") { std::cerr << path << ": bukan berkas ALSFT001\n"; std::exit(1); }
    uint32_t n; f.read(reinterpret_cast<char*>(&n), 4);
    std::vector<Contoh> out; out.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint16_t lp, lt; f.read(reinterpret_cast<char*>(&lp), 2); f.read(reinterpret_cast<char*>(&lt), 2);
        Contoh c; c.lp = lp; c.tok.resize(lt);
        for (int j = 0; j < lt; ++j) { uint16_t v; f.read(reinterpret_cast<char*>(&v), 2); c.tok[j] = v; }
        out.push_back(std::move(c));
    }
    return out;
}

int main(int argc, char** argv) {
    std::cerr << "versi exe: " << ALICE_VERSI << "\n";   // ke stderr: stdout skor bisa dibaca pemanggil
    if (argc != 4) { std::cerr << "pakai: skor_sft_gpu.exe <ckpt.bin> <pasangan.bin> <keluar.txt>\n"; return 1; }
    std::mt19937 rng(1337);
    ModelConfig cfg{};
    ModelTransformer model_cpu;
    if (!muat_model(argv[1], cfg, model_cpu, rng)) { std::cerr << "gagal muat " << argv[1] << "\n"; return 1; }
    auto data = baca_sft(argv[2]);
    const int T = cfg.seq_len;
    GpuModel m = buat_gpu_model(cfg, 1);
    for (int l = 0; l < cfg.n_layer; ++l) m.blocks.push_back(buat_gpu_block(cfg.d_model, cfg.n_head, cfg.d_ff, T, 1));
    gpu_upload_model_from_cpu(m, model_cpu);

    std::ofstream out(argv[3]);
    std::vector<int> in(T), tg(T); std::vector<float> w(T);
    double total = 0; long long n_total = 0;
    for (const auto& c : data) {
        const int L = static_cast<int>(c.tok.size());
        if (L > T + 1) { std::cerr << "contoh lebih panjang dari seq_len+1\n"; return 1; }
        int n = 0;
        for (int j = 0; j < T; ++j) {
            in[j] = (j < L) ? c.tok[j] : 0;
            const bool ada = (j + 1 < L);
            tg[j] = ada ? c.tok[j + 1] : 0;
            w[j] = (ada && j + 1 >= c.lp) ? 1.f : 0.f;
            n += (w[j] != 0.f);
        }
        const double nll = gpu_forward_batch(m, in.data(), tg.data(), 1, w.data());
        out << std::setprecision(10) << nll << " " << n << "\n";
        total += nll; n_total += n;
    }
    std::cout << "contoh: " << data.size() << " | rata nll per token balasan: " << std::fixed << std::setprecision(4)
              << total / std::max<long long>(1, n_total) << "\n";
    return 0;
}
