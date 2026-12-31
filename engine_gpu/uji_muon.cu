// Uji kebenaran A5 Muon (31 Des 2026). Pakai: ./uji_muon.exe [d_model=356] [d_ff=1424] [n_layer=4] [batch=16]
//  (1) langkah Muon GPU (NS lewat tensor core FP16) lawan rujukan CPU double (momentum, Nesterov, normalisasi, NS5, skala,
//      wd) per matriks: galat relatif pembaruan dW & momentum;
//  (2) parameter NON-matriks-blok (embedding, LN, bias) sesudah langkah Muon IDENTIK BIT dgn langkah Adam murni dari state sama;
//  (3) sifat keluaran NS rujukan: rentang nilai singular (lewat nilai eigen O O^T, metode Jacobi).
// Gradien dari forward/backward token acak; 3 langkah Muon dulu supaya momentum tak nol (kondisi nyata).
#include <iostream>
#include <iomanip>
#include <random>
#include <vector>
#include <cmath>
#include "gpu_transformer.cuh"

static std::vector<float> unduh(const float* p, size_t n) { std::vector<float> h(n); CUDA_CHECK(cudaMemcpy(h.data(), p, n * 4, cudaMemcpyDeviceToHost)); return h; }

// Matriks logis Muon di host (gabungan potongan kolom), baris-mayor r x c.
struct MatH { std::string nama; int r, c; std::vector<const GpuParam*> ps; int cb; };
static std::vector<float> rakit(const MatH& M, int jenis) {   // jenis 0 = val, 1 = grad, 2 = m
    std::vector<float> o((size_t)M.r * M.c);
    for (size_t b = 0; b < M.ps.size(); ++b) {
        const GpuParam* p = M.ps[b];
        auto h = unduh(jenis == 0 ? p->val : jenis == 1 ? p->grad : p->m, (size_t)M.r * M.cb);
        for (int i = 0; i < M.r; ++i) for (int j = 0; j < M.cb; ++j) o[(size_t)i * M.c + b * M.cb + j] = h[(size_t)i * M.cb + j];
    }
    return o;
}
// Newton-Schulz kuintik double pada X (m x n, m <= n).
static void ns_cpu(std::vector<double>& X, int m, int n) {
    const double a = 3.4445, b = -4.7750, c = 2.0315;
    std::vector<double> A((size_t)m * m), B((size_t)m * m), Y((size_t)m * n);
    for (int it = 0; it < 5; ++it) {
        for (int i = 0; i < m; ++i) for (int j = 0; j < m; ++j) { double s = 0; for (int q = 0; q < n; ++q) s += X[(size_t)i * n + q] * X[(size_t)j * n + q]; A[(size_t)i * m + j] = s; }
        for (int i = 0; i < m; ++i) for (int j = 0; j < m; ++j) { double s = 0; for (int q = 0; q < m; ++q) s += A[(size_t)i * m + q] * A[(size_t)q * m + j]; B[(size_t)i * m + j] = b * A[(size_t)i * m + j] + c * s; }
        for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) { double s = a * X[(size_t)i * n + j]; for (int q = 0; q < m; ++q) s += B[(size_t)i * m + q] * X[(size_t)q * n + j]; Y[(size_t)i * n + j] = s; }
        X.swap(Y);
    }
}
// Nilai eigen matriks simetris (Jacobi siklik) -> rentang nilai singular = sqrt.
static void eigen_rentang(std::vector<double> S, int m, double& lo, double& hi) {
    for (int sweep = 0; sweep < 30; ++sweep) {
        double off = 0; for (int i = 0; i < m; ++i) for (int j = i + 1; j < m; ++j) off += S[(size_t)i * m + j] * S[(size_t)i * m + j];
        if (off < 1e-22) break;
        for (int p = 0; p < m; ++p) for (int q = p + 1; q < m; ++q) {
            const double apq = S[(size_t)p * m + q]; if (std::fabs(apq) < 1e-300) continue;
            const double th = (S[(size_t)q * m + q] - S[(size_t)p * m + p]) / (2 * apq);
            const double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1)), cs = 1 / std::sqrt(t * t + 1), sn = t * cs;
            for (int k = 0; k < m; ++k) { const double kp = S[(size_t)k * m + p], kq = S[(size_t)k * m + q]; S[(size_t)k * m + p] = cs * kp - sn * kq; S[(size_t)k * m + q] = sn * kp + cs * kq; }
            for (int k = 0; k < m; ++k) { const double pk = S[(size_t)p * m + k], qk = S[(size_t)q * m + k]; S[(size_t)p * m + k] = cs * pk - sn * qk; S[(size_t)q * m + k] = sn * pk + cs * qk; }
        }
    }
    lo = 1e300; hi = 0; for (int i = 0; i < m; ++i) { lo = std::min(lo, S[(size_t)i * m + i]); hi = std::max(hi, S[(size_t)i * m + i]); }
    lo = std::sqrt(std::max(lo, 0.0)); hi = std::sqrt(hi);
}

int main(int argc, char** argv) {
    const int D = argc > 1 ? std::stoi(argv[1]) : 356, F = argc > 2 ? std::stoi(argv[2]) : 1424, L = argc > 3 ? std::stoi(argv[3]) : 4;
    const int B = argc > 4 ? std::stoi(argv[4]) : 16, H = 4, T = 64, V = 8000;
    const double LR = 0.0012, WD = 0.01;
    std::mt19937 rng(1337);
    ModelConfig cfg{V, L, D, H, F, T};
    ModelTransformer cpu = buat_model(cfg, rng);
    GpuModel m = buat_gpu_model(cfg, B);
    for (int l = 0; l < L; ++l) m.blocks.push_back(buat_gpu_block(D, H, F, T, B));
    gpu_upload_model_from_cpu(m, cpu);
    std::vector<int> in(B * T), tg(B * T);
    std::uniform_int_distribution<int> tok(0, V - 1);
    auto isi = [&] { for (int i = 0; i < B * T; ++i) { in[i] = tok(rng); tg[i] = tok(rng); } };
    auto grad = [&] { isi(); gpu_forward_batch(m, in.data(), tg.data(), B); gpu_backward(m, true); gpu_scale_all_grad(m, 1.0 / B); gpu_clip_grad_norm_tunda(m, 200.0); };
    gk_muon = true;
    for (int t = 1; t <= 3; ++t) { grad(); gpu_adam_step_model(m, LR, t, WD); }
    grad();
    CUDA_CHECK(cudaDeviceSynchronize());
    const double skala = m.skala_tunda; float klip = 1; CUDA_CHECK(cudaMemcpy(&klip, m.d_klip, 4, cudaMemcpyDeviceToHost));
    const double fg = skala * klip;
    // Potret sebelum langkah 4.
    ModelTransformer snap = buat_model(cfg, rng); gpu_download_model_to_cpu(m, snap);
    std::vector<double> opt0; gpu_unduh_state_optimizer(m, opt0);
    std::vector<MatH> mats;
    for (int l = 0; l < L; ++l) {
        auto& b = m.blocks[l];
        const char* nm[3] = {"Wq", "Wk", "Wv"}; std::vector<GpuParam>* W[3] = {&b.Wq, &b.Wk, &b.Wv};
        for (int k = 0; k < 3; ++k) { MatH M{"L" + std::to_string(l) + "." + nm[k], D, b.d_head * H, {}, b.d_head}; for (auto& p : *W[k]) M.ps.push_back(&p); mats.push_back(M); }
        mats.push_back({"L" + std::to_string(l) + ".Wo", D, D, {&b.Wo}, D});
        mats.push_back({"L" + std::to_string(l) + ".Wff1", D, b.lebar1, {&b.Wff1}, b.lebar1});
        mats.push_back({"L" + std::to_string(l) + ".Wff2", b.d_ff, D, {&b.Wff2}, D});
    }
    std::vector<std::vector<float>> W0, G0, M0;
    for (auto& M : mats) { W0.push_back(rakit(M, 0)); G0.push_back(rakit(M, 1)); M0.push_back(rakit(M, 2)); }
    // (1) langkah Muon GPU
    gpu_adam_step_model(m, LR, 4, WD);
    CUDA_CHECK(cudaDeviceSynchronize());
    ModelTransformer sesudah_muon = buat_model(cfg, rng); gpu_download_model_to_cpu(m, sesudah_muon);
    std::cout << std::scientific << std::setprecision(3) << "faktor gradien " << fg << " (skala " << skala << ", klip " << klip << ")\n";
    double terburuk = 0, terburuk_m = 0;
    for (size_t k = 0; k < mats.size(); ++k) {
        const MatH& M = mats[k];
        auto W1 = rakit(M, 0), M1 = rakit(M, 2);
        const size_t n = (size_t)M.r * M.c;
        std::vector<double> mb(n), u(n);
        double ss = 0;
        for (size_t e = 0; e < n; ++e) { const double g = (double)G0[k][e] * fg; mb[e] = 0.95 * M0[k][e] + g; u[e] = g + 0.95 * mb[e]; ss += u[e] * u[e]; }
        const bool tr = M.r > M.c; const int mm = std::min(M.r, M.c), nn = std::max(M.r, M.c);
        std::vector<double> X(n);
        for (int i = 0; i < M.r; ++i) for (int j = 0; j < M.c; ++j) X[tr ? (size_t)j * M.r + i : (size_t)i * M.c + j] = u[(size_t)i * M.c + j] / (std::sqrt(ss) + 1e-7);
        ns_cpu(X, mm, nn);
        const double sk = 0.2 * std::sqrt((double)nn);
        double num = 0, den = 0, num_m = 0, den_m = 0;
        for (int i = 0; i < M.r; ++i) for (int j = 0; j < M.c; ++j) {
            const size_t e = (size_t)i * M.c + j;
            const double w0 = W0[k][e], o = X[tr ? (size_t)j * M.r + i : e];
            const double d_ref = -LR * (sk * o + WD * w0), d_gpu = (double)W1[e] - w0;
            num += (d_gpu - d_ref) * (d_gpu - d_ref); den += d_ref * d_ref;
            num_m += (M1[e] - mb[e]) * (M1[e] - mb[e]); den_m += mb[e] * mb[e];
        }
        const double rel = std::sqrt(num / den), rel_m = std::sqrt(num_m / den_m);
        terburuk = std::max(terburuk, rel); terburuk_m = std::max(terburuk_m, rel_m);
        if (k < 6 || k + 6 >= mats.size()) {   // 2 blok pertama/terakhir dicetak; (3) rentang nilai singular pada contoh
            std::vector<double> S((size_t)mm * mm);
            for (int i = 0; i < mm; ++i) for (int j = 0; j < mm; ++j) { double s = 0; for (int q = 0; q < nn; ++q) s += X[(size_t)i * nn + q] * X[(size_t)j * nn + q]; S[(size_t)i * mm + j] = s; }
            double lo, hi; eigen_rentang(S, mm, lo, hi);
            std::cout << "  " << std::left << std::setw(9) << M.nama << std::right << " " << M.r << "x" << M.c << "  galat dW " << rel
                      << "  galat momentum " << rel_m << "  RMS pembaruan " << std::sqrt(den / n) / LR << " x lr"
                      << std::fixed << std::setprecision(3) << "  sigma NS [" << lo << ", " << hi << "]" << std::scientific << std::setprecision(3) << "\n";
        }
    }
    std::cout << "TERBURUK (" << mats.size() << " matriks): galat dW " << terburuk << ", galat momentum " << terburuk_m << "\n";
    // (2) state yang sama, langkah Adam murni -> parameter non-matriks-blok harus identik bit.
    gpu_upload_model_from_cpu(m, snap);
    if (!gpu_unggah_state_optimizer(m, opt0)) { std::cerr << "unggah state gagal\n"; return 1; }
    m.skala_tunda = skala; m.klip_aktif = true;   // gradien masih utuh di buffer (langkah optimizer tak menyentuhnya)
    gk_muon = false;
    gpu_adam_step_model(m, LR, 4, WD);
    CUDA_CHECK(cudaDeviceSynchronize());
    ModelTransformer sesudah_adam = buat_model(cfg, rng); gpu_download_model_to_cpu(m, sesudah_adam);
    auto pa = daftar_parameter(sesudah_muon), pb = daftar_parameter(sesudah_adam), p0 = daftar_parameter(snap);
    size_t beda_non = 0, n_non = 0, beda_blok = 0, n_blok = 0;
    for (size_t i = 0; i < pa.size(); ++i) {
        // matriks blok = yang berubah beda antara kedua jalur; non-blok = embedding/LN/bias -> dihitung terpisah via ukuran
        size_t beda = 0;
        for (size_t e = 0; e < pa[i]->nilai.size(); ++e) beda += (pa[i]->nilai[e] != pb[i]->nilai[e]);
        const size_t n = pa[i]->nilai.size();
        const bool blok = (n == (size_t)D * (D / H)) || (n == (size_t)D * D) || (n == (size_t)D * F);
        if (blok) { beda_blok += beda; n_blok += n; } else { beda_non += beda; n_non += n; }
    }
    std::cout << "non-matriks-blok: " << beda_non << " dari " << n_non << " elemen beda dgn jalur Adam murni (harus 0)\n"
              << "matriks blok    : " << beda_blok << " dari " << n_blok << " elemen beda (harus hampir semua: Muon != Adam)\n";
    return (beda_non == 0) ? 0 : 2;
}
