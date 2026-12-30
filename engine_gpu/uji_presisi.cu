// Uji presisi matmul (22 Des 2026): satu forward+backward dari checkpoint TERLATIH pada batch data val ASLI,
// tulis loss + SEMUA gradien parameter ke berkas (float64) -> dibandingkan antar-build (df64 lawan GK_MM_F32).
// Pakai: ./uji_presisi.exe <ckpt.bin> <val.txt.tok> <keluar.bin> [n_batch=8] [batch=16] [n_aktif=batch]
//   n_aktif < batch menguji batch TIDAK penuh (kapasitas buffer > urutan aktif, spt validasi & batch akhir epoch).
#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <cstring>
#include "gpu_transformer.cuh"

static void tulis(std::ofstream& o, const std::string& nama, const std::vector<double>& v) {
    uint32_t n = nama.size(); uint64_t k = v.size();
    o.write((const char*)&n, 4); o.write(nama.data(), n); o.write((const char*)&k, 8);
    o.write((const char*)v.data(), 8 * k);
}
// K4 (GK_TUNDA): gpu_scale_all_grad tak lagi menyentuh gradien (skala ditunda ke Adam) -> skala diterapkan di sini saat dump.
// Skala uji = 1/NA (pangkat dua utk NA=16), jadi hasilnya identik dgn penskalaan di tempat versi lama.
static double g_skala = 1.0;
static std::vector<double> ambil_f(const float* d, int n) {
    std::vector<float> f(n); CUDA_CHECK(cudaMemcpy(f.data(), d, 4 * n, cudaMemcpyDeviceToHost));
    std::vector<double> v(f.begin(), f.end()); if (g_skala != 1.0) for (auto& x : v) x *= g_skala; return v;
}
static std::vector<double> ambil_d(const gk_r* d, int n) {   // gk_r: double bawaan, float dgn GK_SIMPAN_F32
    std::vector<double> f(n); gk_unduh(f.data(), d, n); if (g_skala != 1.0) for (auto& x : f) x *= g_skala; return f;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "pakai: uji_presisi.exe <ckpt> <val.tok> <keluar> [n_batch] [batch]\n"; return 1; }
    const int NB = argc >= 5 ? std::stoi(argv[4]) : 8, B = argc >= 6 ? std::stoi(argv[5]) : 16;
    const int NA = argc >= 7 ? std::stoi(argv[6]) : B;
    std::mt19937 rng(1337);
    ModelConfig cfg{}; ModelTransformer cpu;
    if (!muat_model(argv[1], cfg, cpu, rng)) { std::cerr << "gagal muat " << argv[1] << "\n"; return 1; }
    const int T = cfg.seq_len;
    std::ifstream f(argv[2], std::ios::binary);
    char magic[8]; unsigned long long src, vs, n; f.read(magic, 8); f.read((char*)&src, 8); f.read((char*)&vs, 8); f.read((char*)&n, 8);
    std::vector<int32_t> tok(n); f.read((char*)tok.data(), 4 * n);
    if (!f || vs != (unsigned long long)cfg.vocab_size) { std::cerr << "berkas token tak cocok\n"; return 1; }
    gk_ffn_swiglu = cpu.swiglu;   // A3
    gk_rope = cpu.rope;           // A4
    GpuModel m = buat_gpu_model(cfg, B);
    for (int l = 0; l < cfg.n_layer; ++l) m.blocks.push_back(buat_gpu_block(cfg.d_model, cfg.n_head, cfg.d_ff, T, B));
    gpu_upload_model_from_cpu(m, cpu);
    std::ofstream o(argv[3], std::ios::binary);
    std::vector<int> in(B * T), tg(B * T);
    for (int b = 0; b < NB; ++b) {
        for (int s = 0; s < NA; ++s) {                       // urutan bersebelahan, tanpa acak: sama di semua build
            const size_t awal = ((size_t)(b * B + s) * 997 * T) % (n - T - 1);
            for (int t = 0; t < T; ++t) { in[s * T + t] = tok[awal + t]; tg[s * T + t] = tok[awal + t + 1]; }
        }
        const float loss = gpu_forward_batch(m, in.data(), tg.data(), NA);
        gpu_backward(m, true);
        gpu_scale_all_grad(m, 1.0 / NA);
#ifdef GK_TUNDA
        g_skala = m.skala_tunda; m.skala_tunda = 1.0;
#endif
        const std::string p = "b" + std::to_string(b) + "/";
        tulis(o, p + "loss", {(double)loss / (NA * T)});
        tulis(o, p + "emb_karakter", ambil_d(m.emb_karakter.grad, m.emb_karakter.size));
        tulis(o, p + "emb_posisi", ambil_f(m.emb_posisi.grad, m.emb_posisi.size));
        tulis(o, p + "ln_akhir", ambil_f(m.ln_akhir_g.grad, m.ln_akhir_g.size));
        tulis(o, p + "b_out", ambil_f(m.b_out.grad, m.b_out.size));
        for (size_t l = 0; l < m.blocks.size(); ++l) {
            auto& k = m.blocks[l]; const std::string q = p + "L" + std::to_string(l) + ".";
            std::vector<double> wq, wk, wv;
            for (int h = 0; h < cfg.n_head; ++h) {
                auto a = ambil_f(k.Wq[h].grad, k.Wq[h].size); wq.insert(wq.end(), a.begin(), a.end());
                a = ambil_f(k.Wk[h].grad, k.Wk[h].size); wk.insert(wk.end(), a.begin(), a.end());
                a = ambil_f(k.Wv[h].grad, k.Wv[h].size); wv.insert(wv.end(), a.begin(), a.end());
            }
            tulis(o, q + "Wq", wq); tulis(o, q + "Wk", wk); tulis(o, q + "Wv", wv);
            tulis(o, q + "Wo", ambil_f(k.Wo.grad, k.Wo.size));
            tulis(o, q + "ln1_g", ambil_f(k.ln1_g.grad, k.ln1_g.size));
            tulis(o, q + "ln2_g", ambil_f(k.ln2_g.grad, k.ln2_g.size));
            tulis(o, q + "Wff1", ambil_f(k.Wff1.grad, k.Wff1.size));
            tulis(o, q + "bff1", ambil_f(k.bff1.grad, k.bff1.size));
            tulis(o, q + "Wff2", ambil_f(k.Wff2.grad, k.Wff2.size));
        }
    }
    std::cout << "selesai: " << NB << " batch -> " << argv[3] << "\n";
    return 0;
}
