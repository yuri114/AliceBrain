// DPO (Direct Preference Optimization, Rafailov dkk. 2023) untuk generator AliceBrain (22 Nov 2026).
//
// KENAPA ADA
// ----------
// Langkah 0 (21 Nov): di kolam 8 calon sft_k5_d464, 83% pesan punya >= 1 balasan LAYAK, tapi tiap sampel layak hanya ~1/3
// dan MMI cuma 43%. Model sering BISA, peluangnya yang salah taruh. DPO menaikkan peluang balasan yang dinilai layak dan
// menurunkan balasan salah tangkap, dari calon model SENDIRI, relatif terhadap model acuan beku:
//     D   = [logp(yw) - logp(yl)] - [logp_ref(yw) - logp_ref(yl)]
//     L   = -log sigmoid(beta * D)            (+ alpha * nll(yw), opsional, menahan kefasihan)
// Turunan terhadap nll (= -logp) tiap urutan:  dL/dnll(yw) = beta*s + alpha,  dL/dnll(yl) = -beta*s,  s = sigmoid(-beta*D).
// Gradien penuh = sum_urutan skala * grad(nll urutan) -- persis jalur gpu_skala_dlogits_baris yang sudah diuji
// (test_sft_kontras: linearitas LOLOS). Logp acuan dihitung SEKALI di depan (skor_sft_gpu.exe, model acuan) -> dibaca.
//
// Data: dua berkas ALSFT001 SEJAJAR (contoh ke-i = pasangan ke-i): menang.bin, kalah.bin; dua berkas skor acuan
// ("nll ntok" per baris, keluaran skor_sft_gpu dgn model acuan). Disiapkan data_prep/buat_dpo.py.
//
// Pakai: latih_dpo_gpu.exe <ckpt_awal> <keluar.bin> <menang.bin> <kalah.bin> <ref_menang.txt> <ref_kalah.txt>
//                          <val_menang.bin> <val_kalah.bin> <ref_val_menang.txt> <ref_val_kalah.txt> <sft_val.bin>
//                          <epoch> <lr> <batch_pasangan> <beta> [alpha=0] [wd=0] [seed=1337]
// Keluaran: <keluar>_ep<N>.bin tiap epoch; <keluar>.bin = epoch dgn akurasi preferensi val tertinggi. Tanpa resume tengah
// epoch (run pendek). Log tiap epoch: loss DPO, akurasi preferensi (D > 0), margin rata, val loss SFT (pengawas kefasihan).
#define main latih_sft_main
#include "latih_sft_gpu.cu"
#undef main

static std::vector<double> baca_ref(const std::string& p) {
    std::ifstream f(p);
    if (!f) { std::cerr << "gagal buka " << p << "\n"; std::exit(1); }
    std::vector<double> out; double nll; long long n;
    while (f >> nll >> n) out.push_back(nll);
    return out;
}

static inline double sigm(double x) { return x >= 0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x)); }

struct HasilDpo { double loss, akurasi, margin; };

// DPO pada satu kelompok k pasangan: slot 0..k-1 menang, k..2k-1 kalah. Mengisi skala bila `skala` != nullptr.
static HasilDpo dpo_kelompok(GpuModel& m, const std::vector<Contoh>& W, const std::vector<Contoh>& Lk,
                             const std::vector<double>& rW, const std::vector<double>& rL, const int* idx, int k,
                             double beta, double alpha, std::vector<int>& in, std::vector<int>& tg, std::vector<float>& w,
                             std::vector<float>& lb, float* skala) {
    const int T = m.seq_len;
    for (int b = 0; b < k; ++b) {
        isi_slot(W[idx[b]], T, &in[b * T], &tg[b * T], &w[b * T]);
        isi_slot(Lk[idx[b]], T, &in[(k + b) * T], &tg[(k + b) * T], &w[(k + b) * T]);
    }
    gpu_forward_batch(m, in.data(), tg.data(), 2 * k, w.data(), lb.data());
    HasilDpo h{0, 0, 0};
    for (int b = 0; b < k; ++b) {
        const double nw = jumlah_slot(lb, b, T), nl = jumlah_slot(lb, k + b, T);
        const double D = (-nw + nl) - (-rW[idx[b]] + rL[idx[b]]);
        h.loss += -std::log(std::max(1e-300, sigm(beta * D)));
        h.akurasi += D > 0;
        h.margin += D;
        if (skala) {
            const double s = sigm(-beta * D);
            const float sw = static_cast<float>(beta * s + alpha), sl = static_cast<float>(-beta * s);
            for (int j = 0; j < T; ++j) { skala[b * T + j] = sw; skala[(k + b) * T + j] = sl; }
        }
    }
    return h;
}

static HasilDpo dpo_val(GpuModel& m, const std::vector<Contoh>& W, const std::vector<Contoh>& Lk, const std::vector<double>& rW,
                        const std::vector<double>& rL, int B, double beta) {
    const int T = m.seq_len;
    std::vector<int> in(2 * B * T), tg(2 * B * T), idx(B); std::vector<float> w(2 * B * T), lb(2 * B * T);
    HasilDpo tot{0, 0, 0};
    for (size_t mulai = 0; mulai < W.size(); mulai += B) {
        const int k = static_cast<int>(std::min<size_t>(B, W.size() - mulai));
        for (int b = 0; b < k; ++b) idx[b] = static_cast<int>(mulai + b);
        HasilDpo h = dpo_kelompok(m, W, Lk, rW, rL, idx.data(), k, beta, 0, in, tg, w, lb, nullptr);
        tot.loss += h.loss; tot.akurasi += h.akurasi; tot.margin += h.margin;
    }
    const double n = std::max<size_t>(1, W.size());
    return {tot.loss / n, 100.0 * tot.akurasi / n, tot.margin / n};
}

#ifndef DPO_TANPA_MAIN
int main(int argc, char** argv) {
    std::cout << "versi exe: " << ALICE_VERSI << "\n";
    if (argc < 16) {
        std::cerr << "pakai: latih_dpo_gpu.exe <ckpt_awal> <keluar.bin> <menang.bin> <kalah.bin> <ref_menang.txt> <ref_kalah.txt> "
                     "<val_menang.bin> <val_kalah.bin> <ref_val_menang.txt> <ref_val_kalah.txt> <sft_val.bin> <epoch> <lr> "
                     "<batch_pasangan> <beta> [alpha=0] [wd=0] [seed=1337]\n";
        return 1;
    }
    const std::string AWAL = argv[1], KELUAR = argv[2];
    auto W = baca_sft(argv[3]), Lk = baca_sft(argv[4]);
    auto rW = baca_ref(argv[5]), rL = baca_ref(argv[6]);
    auto vW = baca_sft(argv[7]), vL = baca_sft(argv[8]);
    auto vrW = baca_ref(argv[9]), vrL = baca_ref(argv[10]);
    auto sval = baca_sft(argv[11]);
    const int EPOCH = std::stoi(argv[12]);
    const double LR = std::stod(argv[13]);
    const int B = std::stoi(argv[14]);
    const double BETA = std::stod(argv[15]);
    const double ALPHA = (argc >= 17) ? std::stod(argv[16]) : 0.0;
    const double WD = (argc >= 18) ? std::stod(argv[17]) : 0.0;
    const unsigned SEED = (argc >= 19) ? static_cast<unsigned>(std::stoul(argv[18])) : 1337u;
    if (W.size() != Lk.size() || W.size() != rW.size() || W.size() != rL.size() || vW.size() != vL.size() ||
        vW.size() != vrW.size() || vW.size() != vrL.size()) {
        std::cerr << "jumlah tak sejajar: menang " << W.size() << " kalah " << Lk.size() << " ref " << rW.size() << "/" << rL.size()
                  << " | val " << vW.size() << "/" << vL.size() << " ref " << vrW.size() << "/" << vrL.size() << "\n";
        return 1;
    }
    std::mt19937 rng(SEED);
    ModelConfig cfg{}; ModelTransformer cpu;
    if (!muat_model(AWAL, cfg, cpu, rng)) { std::cerr << "gagal muat " << AWAL << "\n"; return 1; }
    const int T = cfg.seq_len;
    for (auto* s : {&W, &Lk, &vW, &vL, &sval})
        for (auto& c : *s)
            if (static_cast<int>(c.tok.size()) > T + 1) { std::cerr << "contoh lebih panjang dari seq_len+1\n"; return 1; }
    GpuModel m = buat_gpu_model(cfg, 2 * B);
    for (int l = 0; l < cfg.n_layer; ++l) m.blocks.push_back(buat_gpu_block(cfg.d_model, cfg.n_head, cfg.d_ff, T, 2 * B));
    gpu_upload_model_from_cpu(m, cpu);
    gpu_reset_optimizer_state(m);
    const std::string D = dasar(KELUAR);
    const int per_epoch = static_cast<int>((W.size() + B - 1) / B), total = EPOCH * per_epoch;
    std::cout << "DPO: awal=" << AWAL << " | pasangan latih " << W.size() << " val " << vW.size() << " | sft_val " << sval.size()
              << "\nepoch=" << EPOCH << " lr=" << LR << " batch=" << B << " beta=" << BETA << " alpha=" << ALPHA << " wd=" << WD
              << " seed=" << SEED << " | " << per_epoch << " langkah/epoch\n";
    auto lapor = [&](const std::string& label) {
        HasilDpo v = dpo_val(m, vW, vL, vrW, vrL, B, BETA);
        const double sv = val_loss(m, sval, B);
        std::cout << label << " val: loss DPO " << std::fixed << std::setprecision(4) << v.loss << " | akurasi preferensi "
                  << std::setprecision(1) << v.akurasi << "% | margin " << std::setprecision(3) << v.margin
                  << " | val loss SFT " << std::setprecision(4) << sv << "\n" << std::flush;
        return v.akurasi;
    };
    lapor("epoch  0");
    std::vector<int> urutan(W.size()), in(2 * B * T), tg(2 * B * T);
    std::vector<float> w(2 * B * T), lb(2 * B * T), skala(2 * B * T);
    double terbaik = -1; int g = 0;
    for (int ep = 1; ep <= EPOCH; ++ep) {
        std::iota(urutan.begin(), urutan.end(), 0);
        acak_urutan(urutan, rng);
        HasilDpo lat{0, 0, 0};
        for (int s = 0; s < per_epoch; ++s) {
            const size_t mulai = static_cast<size_t>(s) * B;
            const int k = static_cast<int>(std::min<size_t>(B, W.size() - mulai));
            HasilDpo h = dpo_kelompok(m, W, Lk, rW, rL, &urutan[mulai], k, BETA, ALPHA, in, tg, w, lb, skala.data());
            lat.loss += h.loss; lat.akurasi += h.akurasi; lat.margin += h.margin;
            gpu_skala_dlogits_baris(m, skala.data());
            gpu_backward(m, true);
            gpu_scale_all_grad(m, 1.0 / k);
            #ifdef GK_TUNDA
            gpu_clip_grad_norm_tunda(m, MAX_GRAD_NORM);   // K4: tanpa sinkronisasi (normanya memang tak dipakai di sini)
#else
            gpu_clip_grad_norm(m, MAX_GRAD_NORM);
#endif
            gpu_adam_step_model(m, lr_cosine_dengan_warmup(LR, g, std::min(WARMUP_STEPS, total / 10 + 1), total), g + 1, WD);
            ++g;
        }
        const double n = static_cast<double>(W.size());
        std::cout << "epoch " << std::setw(2) << ep << " latih: loss DPO " << std::fixed << std::setprecision(4) << lat.loss / n
                  << " | akurasi " << std::setprecision(1) << 100.0 * lat.akurasi / n << "% | margin " << std::setprecision(3)
                  << lat.margin / n << "\n";
        const double akur = lapor("epoch " + std::to_string(ep));
        gpu_download_model_to_cpu(m, cpu);
        simpan_model(D + "_ep" + std::to_string(ep) + ".bin", cfg, cpu);
        if (akur > terbaik) { terbaik = akur; simpan_model(KELUAR, cfg, cpu); std::cout << "  -> TERBAIK -> " << KELUAR << "\n"; }
    }
    std::cout << "=== DPO selesai === akurasi preferensi val terbaik " << std::setprecision(1) << terbaik << "%\n";
    return 0;
}
#endif
