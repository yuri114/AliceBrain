// SFT + LOSS BANTU PENYELARASAN PARAFRASE (16 Nov 2026, sesudah probe parafrase & plafon tokenizer).
//
// KENAPA ADA
// ----------
// Uji dosis: hafalan pertanyaan latih 100% tapi fakta yang sama ditanya dgn kalimat lain tetap ~1/3. Probe parafrase:
// keadaan model di posisi TERAKHIR pesan (yang meramal token balasan pertama) hanya cocok antar-parafrase setingkat
// tumpang-tindih token (45,5% lawan 41,5%), dan saat cocok fakta benar terpilih 46,5% lawan 21,8% (p = 0,0006).
// Tokenizer batas kata tidak menolong (+2,5, p = 0,46). Jadi yang dicoba: OBJEKTIF yang secara langsung meminta dua
// kalimat tanya untuk fakta yang sama berdekatan di posisi itu.
//
// LOSS
// ----
// Tiap langkah: B contoh SFT biasa (persis latih_sft_gpu) + P pasangan parafrase (P fakta berbeda, 2 kalimat tanya
// latih berbeda per fakta; slot berbobot loss 0 -> tak menyumbang nll). h_i = X_norm_akhir (keluaran LN akhir) di baris
// lp-1 (token terakhir pesan) dari 2P slot itu. NT-Xent (SimCLR) di host, double:
//     u_i = h_i / |h_i|,  s_ij = u_i.u_j / tau,  L_i = -s_{i,p(i)} + log sum_{j != i} exp(s_ij)
//     L = sum nll(balasan) + lambda * sum_i L_i          (lalu 1/B seperti biasa)
// Gradien dL/dh disuntikkan ke X_norm_akhir.grad SESUDAH proyeksi keluaran dan SEBELUM backward LN akhir (jalur yang
// sama dgn latih_semantik_gpu). lambda = 0 -> pasangan tak diforward sama sekali = latih_sft_gpu persis.
// Pengambilan pasangan memakai RNG ber-seed (seed_aux + langkah_global) -> resume tepat tanpa mengubah format state.
//
// Pakai: latih_sft_selaras_gpu.exe <ckpt_awal> <keluar.bin> <train.bin> <val.bin> <epoch> <lr> <batch> <wd> <seed>
//                                  <grup.txt> <lambda> <tau> <P> [seed_aux=4242] [maks_contoh_train=0] [mode=terakhir]
//   mode terakhir : h = X_norm_akhir di baris lp-1 (token terakhir pesan), 2P slot, pasangan 2q <-> 2q+1.
//   mode balasan  : (16 Nov, sesudah analisis_tertukar) h = rata X_norm_akhir di posisi lp-1 .. lp+2 (keadaan yang meramal
//     token jawaban 1-4, tempat pemilihan fakta terjadi). Dua kalimat tanya fakta sama punya jawaban IDENTIK, jadi
//     tanpa pengecoh keras NT-Xent bisa dipenuhi oleh token jawaban itu sendiri. Maka tiap pasangan diberi slot ketiga:
//     pesan dari fakta LAIN + jawaban yang SAMA (bukan jangkar, hanya di penyebut). 3P slot.
//   grup.txt: satu baris per fakta = indeks contoh train.bin (>= 2) yang berupa kalimat tanya BERBEDA untuk fakta itu.
// Uji: test_sft_selaras.exe (turunan numerik NT-Xent, gradcheck rantai penuh, regresi backward).
#define main latih_sft_main_asli
#include "latih_sft_gpu.cu"
#undef main

// NT-Xent umum atas n2 = pas.size() vektor. pas[i] = indeks pasangan positif i, atau -1 (bukan jangkar: hanya muncul di
// penyebut jangkar lain, mis. pengecoh keras). Mengembalikan jumlah L_i atas jangkar; dH = d(jumlah)/dH; benar = jumlah
// jangkar yang tetangga terdekatnya (j != i) adalah pasangannya.
static double ntxent_pas(const std::vector<double>& H, const std::vector<int>& pas, int d, double tau,
                         std::vector<double>& dH, int& benar) {
    const int n2 = static_cast<int>(pas.size());
    std::vector<double> U(H.size()), nrm(n2);
    for (int i = 0; i < n2; ++i) {
        double s = 0; for (int k = 0; k < d; ++k) s += H[i * d + k] * H[i * d + k];
        nrm[i] = std::sqrt(s);
        for (int k = 0; k < d; ++k) U[i * d + k] = H[i * d + k] / nrm[i];
    }
    std::vector<double> S(n2 * n2, 0.0), G(n2 * n2, 0.0);
    for (int i = 0; i < n2; ++i)
        for (int j = 0; j < n2; ++j) {
            double s = 0; for (int k = 0; k < d; ++k) s += U[i * d + k] * U[j * d + k];
            S[i * n2 + j] = s / tau;
        }
    double L = 0; benar = 0;
    for (int i = 0; i < n2; ++i) {
        const int p = pas[i];
        if (p < 0) continue;
        double mx = -1e300; int am = -1;
        for (int j = 0; j < n2; ++j) if (j != i && S[i * n2 + j] > mx) { mx = S[i * n2 + j]; am = j; }
        benar += (am == p);
        double z = 0; for (int j = 0; j < n2; ++j) if (j != i) z += std::exp(S[i * n2 + j] - mx);
        L += -S[i * n2 + p] + mx + std::log(z);
        for (int j = 0; j < n2; ++j) if (j != i) G[i * n2 + j] = std::exp(S[i * n2 + j] - mx) / z - (j == p ? 1.0 : 0.0);
    }
    dH.assign(H.size(), 0.0);
    for (int i = 0; i < n2; ++i) {
        std::vector<double> dU(d, 0.0);
        for (int j = 0; j < n2; ++j) {
            const double c = (G[i * n2 + j] + G[j * n2 + i]) / tau;
            if (c != 0) for (int k = 0; k < d; ++k) dU[k] += c * U[j * d + k];
        }
        double proj = 0; for (int k = 0; k < d; ++k) proj += dU[k] * U[i * d + k];
        for (int k = 0; k < d; ++k) dH[i * d + k] = (dU[k] - proj * U[i * d + k]) / nrm[i];
    }
    return L;
}

// Bentuk lama (mode terakhir): pasangan 2q <-> 2q+1, semua jangkar.
static double ntxent(const std::vector<double>& H, int n2, int d, double tau, std::vector<double>& dH, int& benar) {
    std::vector<int> pas(n2);
    for (int i = 0; i < n2; ++i) pas[i] = i ^ 1;
    return ntxent_pas(H, pas, d, tau, dH, benar);
}

// MODE BALASAN: baris representasi satu slot = posisi lp-1 .. lp-2+KB (keadaan yang meramal token jawaban 1..KB),
// dipotong di panjang contoh dan T. h = rata baris-baris itu.
constexpr int KB_BALASAN = 4;
static void ambil_h(GpuModel& m, const std::vector<int>& baris, std::vector<double>& H);
static void baris_balasan(const Contoh& c, int sl, int T, std::vector<int>& out) {
    out.clear();
    const int L = static_cast<int>(c.tok.size());
    for (int j = c.lp - 1; j < std::min({c.lp - 1 + KB_BALASAN, L, T}); ++j) out.push_back(sl * T + j);
}
// H (n x d) = rata baris tiap item.
static void ambil_h_rata(GpuModel& m, const std::vector<std::vector<int>>& item, std::vector<double>& H) {
    const int d = m.d_model;
    H.assign(item.size() * d, 0.0);
    std::vector<double> r;
    for (size_t i = 0; i < item.size(); ++i) {
        ambil_h(m, item[i], r);
        for (size_t b = 0; b < item[i].size(); ++b)
            for (int k = 0; k < d; ++k) H[i * d + k] += r[b * d + k] / item[i].size();
    }
}
// Sebar dH item ke baris-barisnya (turunan rata = 1/n per baris).
static void sebar_rata(const std::vector<std::vector<int>>& item, const std::vector<double>& dH, int d,
                       std::vector<int>& baris, std::vector<double>& g) {
    baris.clear(); g.clear();
    for (size_t i = 0; i < item.size(); ++i)
        for (int r : item[i]) {
            baris.push_back(r);
            for (int k = 0; k < d; ++k) g.push_back(dH[i * d + k] / item[i].size());
        }
}

// Tarik h (baris `baris`) dari X_norm_akhir forward terakhir.
static void ambil_h(GpuModel& m, const std::vector<int>& baris, std::vector<double>& H) {
    const int d = m.d_model;
    H.resize(baris.size() * d);
    for (size_t i = 0; i < baris.size(); ++i)
        CUDA_CHECK(cudaMemcpy(&H[i * d], m.X_norm_akhir.val + static_cast<size_t>(baris[i]) * d, sizeof(double) * d,
                              cudaMemcpyDeviceToHost));
}

// gpu_backward (gpu_transformer.cuh) PERSIS, dengan satu tambahan: sesudah gradien proyeksi keluaran menulis
// X_norm_akhir.grad, gradien `g` (baris.size() x d) DITAMBAHKAN ke baris-baris itu, lalu backward LN akhir & blok.
// baris kosong -> identik gpu_backward (diuji test_sft_selaras.exe bagian 3).
static void backward_suntik(GpuModel& m, const std::vector<int>& baris, const std::vector<double>& g) {
    int panjang = m.n_aktif * m.seq_len, d_model = m.d_model;
    gpu_zero_all_grad(m);
    dbuf_zero_grad(m.X_norm_akhir);
    gpu_zero_d(m.X0.grad, panjang * d_model);
    gpu_zero_d(m.dX_last, panjang * d_model);
    gpu_jumlah_kolom_tambah(m.logits.grad, m.b_out.grad, panjang, m.vocab_size);
    gpu_matmul_tied_backward(m.X_norm_akhir.val, m.emb_karakter.val, m.logits.grad,
                              m.X_norm_akhir.grad, m.emb_karakter.grad, m.dx_parsial,
                              panjang, d_model, m.vocab_size);
    std::vector<double> r(d_model);
    for (size_t i = 0; i < baris.size(); ++i) {
        double* dst = m.X_norm_akhir.grad + static_cast<size_t>(baris[i]) * d_model;
        CUDA_CHECK(cudaMemcpy(r.data(), dst, sizeof(double) * d_model, cudaMemcpyDeviceToHost));
        for (int k = 0; k < d_model; ++k) r[k] += g[i * d_model + k];
        CUDA_CHECK(cudaMemcpy(dst, r.data(), sizeof(double) * d_model, cudaMemcpyHostToDevice));
    }
    gpu_layernorm_backward_dd(m.X_norm_akhir.grad, m.ln_akhir_g.val, m.xhat_akhir, m.invstd_akhir, m.dX_last,
                              m.ln_akhir_g.grad, m.ln_akhir_b.grad, panjang, d_model);
    int n_layer = static_cast<int>(m.blocks.size());
    for (int i = n_layer - 1; i >= 0; --i) {
        const double* X_in = (i == 0) ? m.X0.val : m.blocks[i - 1].X_out;
        const double* dXout = (i == n_layer - 1) ? m.dX_last : m.blocks[i + 1].dX_in;
        backward_block(m.blocks[i], X_in, dXout, m.blocks[i].dX_in, m.mask, m.n_aktif);
    }
    gpu_embed_backward_tied_rows(m.blocks[0].dX_in, m.d_token, m.emb_karakter.grad, m.emb_posisi.grad, panjang, m.seq_len, d_model);
}

static std::vector<std::vector<int>> baca_grup(const std::string& path, size_t n_train) {
    std::ifstream f(path);
    if (!f) { std::cerr << "gagal buka " << path << "\n"; std::exit(1); }
    std::vector<std::vector<int>> out; std::string baris;
    while (std::getline(f, baris)) {
        std::istringstream ss(baris); std::vector<int> g; int x;
        while (ss >> x) { if (x < 0 || static_cast<size_t>(x) >= n_train) { std::cerr << "indeks grup di luar train\n"; std::exit(1); } g.push_back(x); }
        if (g.size() >= 2) out.push_back(g);
    }
    return out;
}

// Pilih P fakta berbeda, 2 anggota berbeda tiap fakta. Deterministik dari (seed_aux, langkah_global).
static void pilih_pasangan(const std::vector<std::vector<int>>& grup, int P, unsigned seed_aux, int langkah,
                           std::vector<int>& idx, std::vector<int>* grup_out = nullptr) {
    std::mt19937 r(seed_aux * 1000003u + static_cast<unsigned>(langkah));
    idx.clear();
    std::vector<int> dipakai;
    while (static_cast<int>(dipakai.size()) < P) {
        const int g = std::uniform_int_distribution<int>(0, static_cast<int>(grup.size()) - 1)(r);
        if (std::find(dipakai.begin(), dipakai.end(), g) != dipakai.end()) continue;
        dipakai.push_back(g);
        const auto& a = grup[g];
        const int i = std::uniform_int_distribution<int>(0, static_cast<int>(a.size()) - 1)(r);
        int j = std::uniform_int_distribution<int>(0, static_cast<int>(a.size()) - 2)(r);
        if (j >= i) ++j;
        idx.push_back(a[i]); idx.push_back(a[j]);
    }
    if (grup_out) *grup_out = dipakai;
}

// MODE BALASAN: untuk tiap pasangan (grup g), pengecoh keras = pesan contoh dari grup LAIN + balasan pasangan ini
// (buat_negatif). Deterministik dari (seed_aux, langkah); RNG terpisah dari pilih_pasangan supaya pasangan identik
// dgn mode terakhir pada langkah yang sama.
static void pilih_pengecoh(const std::vector<std::vector<int>>& grup, const std::vector<Contoh>& train,
                           const std::vector<int>& idx, const std::vector<int>& gq, unsigned seed_aux, int langkah,
                           int T, std::vector<Contoh>& neg) {
    std::mt19937 r(seed_aux * 1000003u + static_cast<unsigned>(langkah) + 7919u);
    neg.assign(gq.size(), Contoh{});
    for (size_t q = 0; q < gq.size(); ++q) {
        for (int coba = 0;; ++coba) {
            const int g = std::uniform_int_distribution<int>(0, static_cast<int>(grup.size()) - 1)(r);
            if (g == gq[q]) continue;
            const int e = grup[g][std::uniform_int_distribution<int>(0, static_cast<int>(grup[g].size()) - 1)(r)];
            if (buat_negatif(train[idx[2 * q]], train[e], T, neg[q])) break;
            if (coba > 1000) { std::cerr << "pengecoh tak ditemukan\n"; std::exit(1); }
        }
    }
}

#ifndef SELARAS_TANPA_MAIN
int main(int argc, char** argv) {
    if (argc < 14) {
        std::cerr << "pakai: latih_sft_selaras_gpu.exe <ckpt_awal> <keluar.bin> <train.bin> <val.bin> <epoch> <lr> <batch> "
                     "<wd> <seed> <grup.txt> <lambda> <tau> <P> [seed_aux=4242] [maks_contoh_train=0] [mode=terakhir|balasan] [sft_n=0]\n";
        return 1;
    }
    const std::string AWAL = argv[1], KELUAR = argv[2], PATH_TRAIN = argv[3], PATH_VAL = argv[4];
    const int EPOCH = std::stoi(argv[5]);
    const double LR = std::stod(argv[6]);
    const int B = std::stoi(argv[7]);
    const double WD = std::stod(argv[8]);
    const unsigned SEED = static_cast<unsigned>(std::stoul(argv[9]));
    const std::string PATH_GRUP = argv[10];
    const double LAMBDA = std::stod(argv[11]), TAU = std::stod(argv[12]);
    const int P = std::stoi(argv[13]);
    const unsigned SEED_AUX = (argc >= 15) ? static_cast<unsigned>(std::stoul(argv[14])) : 4242u;
    const size_t MAKS = (argc >= 16) ? static_cast<size_t>(std::stoull(argv[15])) : 0;
    const std::string MODE = (argc >= 17) ? argv[16] : "terakhir";
    // sft_n > 0: batch SFT hanya dari contoh train[0, sft_n) (17 Nov: SFT k4 saja; contoh fakta di atasnya hanya dipakai
    // sebagai slot pasangan NT-Xent berbobot 0). 0 = semua contoh (perilaku lama persis).
    const size_t SFT_N_ARG = (argc >= 18) ? static_cast<size_t>(std::stoull(argv[17])) : 0;
    if (MODE != "terakhir" && MODE != "balasan") { std::cerr << "mode harus terakhir atau balasan\n"; return 1; }
    const bool SELARAS = LAMBDA > 0, BALASAN = MODE == "balasan";
    const std::string D = dasar(KELUAR);
    const std::string PATH_STATE = D + "_sft_state.bin", PATH_TERAKHIR = D + "_terakhir.bin";

    std::mt19937 rng(SEED);
    StateSft st;
    bool lanjut = muat_state(PATH_STATE, st);
    ModelConfig cfg{};
    ModelTransformer model_cpu;
    const std::string sumber = lanjut ? PATH_TERAKHIR : AWAL;
    if (!muat_model(sumber, cfg, model_cpu, rng)) { std::cerr << "gagal muat " << sumber << "\n"; return 1; }
    if (lanjut && !st.bobot.empty()) {
        if (!pasang_bobot(model_cpu, st.bobot)) { std::cerr << "bobot di state tak cocok dengan " << sumber << "\n"; return 1; }
        std::cout << "bobot dipulihkan dari state (" << st.bobot.size() << " parameter)\n";
    }
    auto train = baca_sft(PATH_TRAIN, MAKS);
    auto val = baca_sft(PATH_VAL);
    for (auto* set : {&train, &val})
        for (auto& c : *set)
            if (static_cast<int>(c.tok.size()) > cfg.seq_len + 1) { std::cerr << "contoh lebih panjang dari seq_len+1\n"; return 1; }
    const auto grup = SELARAS ? baca_grup(PATH_GRUP, train.size()) : std::vector<std::vector<int>>();
    if (SELARAS && static_cast<int>(grup.size()) < P) { std::cerr << "grup lebih sedikit dari P\n"; return 1; }
    if (SELARAS && BALASAN) {   // syarat mode balasan: anggota satu grup berjawaban identik (KB token pertama)
        int beda = 0;
        for (const auto& g : grup)
            for (int e : g) {
                const Contoh& a = train[g[0]]; const Contoh& b = train[e];
                for (int j = 0; j < KB_BALASAN; ++j)
                    if (a.lp + j >= static_cast<int>(a.tok.size()) || b.lp + j >= static_cast<int>(b.tok.size()) ||
                        a.tok[a.lp + j] != b.tok[b.lp + j]) { ++beda; break; }
            }
        if (beda) { std::cerr << beda << " anggota grup berjawaban beda di " << KB_BALASAN << " token pertama\n"; return 1; }
    }
    const int T = cfg.seq_len;
    const size_t N_SFT = (SFT_N_ARG > 0) ? std::min(SFT_N_ARG, train.size()) : train.size();
    const int langkah_per_epoch = static_cast<int>((N_SFT + B - 1) / B);
    const int total_langkah = EPOCH * langkah_per_epoch;

    // Kapasitas: 2B (val_selisih memakai separuh kapasitas untuk positif, seperti latih_sft_gpu) atau B + 2P.
    const int KAP = std::max(2 * B, B + (SELARAS ? (BALASAN ? 3 : 2) * P : 0));
    GpuModel m = buat_gpu_model(cfg, KAP);
    for (int l = 0; l < cfg.n_layer; ++l) m.blocks.push_back(buat_gpu_block(cfg.d_model, cfg.n_head, cfg.d_ff, T, KAP));
    gpu_upload_model_from_cpu(m, model_cpu);
    long long n_param = 0;
    for (auto& p : daftar_parameter(model_cpu)) n_param += static_cast<long long>(p->nilai.size());

    std::cout << "SFT: awal=" << AWAL << " (" << n_param << " param, d_model " << cfg.d_model << ", " << cfg.n_layer
              << " lapis) | train " << train.size() << " contoh | val " << val.size() << " contoh\n"
              << "epoch=" << EPOCH << " lr=" << LR << " batch=" << B << " wd=" << WD << " seed=" << SEED
              << " | " << langkah_per_epoch << " langkah/epoch, total " << total_langkah << "\n";
    if (N_SFT < train.size()) std::cout << "SFT hanya dari contoh [0, " << N_SFT << ") dari " << train.size() << "\n";
    if (SELARAS) std::cout << "SELARAS mode " << MODE << ": lambda=" << LAMBDA << " tau=" << TAU << " P=" << P << " seed_aux=" << SEED_AUX
                           << " | " << grup.size() << " grup fakta\n";
    else std::cout << "SELARAS mati (lambda=0): jalur latih_sft_gpu persis\n";
    std::cout << std::flush;
    auto cetak_selisih = [&](const char* label) {
        double rata, positif;
        val_selisih(m, val, rata, positif);
        std::cout << "  " << label << " selisih val nll(r|m')-nll(r|m) = " << std::fixed << std::setprecision(4) << rata
                  << " nats/token | lebih mungkin di pesan sendiri: " << std::setprecision(1) << positif << "%\n" << std::flush;
    };
    if (lanjut) {
        if (!gpu_unggah_state_optimizer(m, st.opt)) { std::cerr << "state optimizer tak cocok ukurannya\n"; return 1; }
        std::cout << "LANJUT dari state: epoch " << st.epoch << " langkah " << st.langkah_epoch << "/" << langkah_per_epoch
                  << " (global " << st.langkah_global << ")\n" << std::flush;
    } else {
        gpu_reset_optimizer_state(m);
        double v0 = val_loss(m, val, B);
        std::cout << "epoch  0 (sebelum SFT) -> val loss balasan=" << std::fixed << std::setprecision(4) << v0
                  << " (ppl " << std::setprecision(2) << std::exp(v0) << ")\n" << std::flush;
        cetak_selisih("epoch  0");
    }

    std::vector<int> urutan(N_SFT);
    std::vector<int> in(KAP * T), tg(KAP * T); std::vector<float> w(KAP * T);
    std::vector<int> idx_pas, baris_h, gq, pas3; std::vector<double> H, dH, g_baris;
    std::vector<Contoh> neg; std::vector<std::vector<int>> item;
    double log_aux = 0; long long log_benar = 0, log_n = 0;
    for (int ep = st.epoch; ep <= EPOCH; ++ep) {
        auto t0 = std::chrono::steady_clock::now();
        if (lanjut && ep == st.epoch) { std::istringstream ss(st.rng_epoch); ss >> rng; }
        else { std::ostringstream ss; ss << rng; st.rng_epoch = ss.str(); st.langkah_epoch = 0; st.loss_akum = 0; st.tok_akum = 0; }
        std::iota(urutan.begin(), urutan.end(), 0);
        std::shuffle(urutan.begin(), urutan.end(), rng);
        st.epoch = ep;

        for (int s = st.langkah_epoch; s < langkah_per_epoch; ++s) {
            const size_t mulai = static_cast<size_t>(s) * B;
            const int k = static_cast<int>(std::min<size_t>(B, N_SFT - mulai));
            long long n_tok = 0;
            for (int b = 0; b < k; ++b) n_tok += isi_slot(train[urutan[mulai + b]], T, &in[b * T], &tg[b * T], &w[b * T]);
            const double lr = lr_cosine_dengan_warmup(LR, st.langkah_global, WARMUP_STEPS, total_langkah);
            if (!SELARAS) {
                st.loss_akum += gpu_forward_batch(m, in.data(), tg.data(), k, w.data());
                gpu_backward(m, true);
            } else if (BALASAN) {
                pilih_pasangan(grup, P, SEED_AUX, st.langkah_global, idx_pas, &gq);
                pilih_pengecoh(grup, train, idx_pas, gq, SEED_AUX, st.langkah_global, T, neg);
                item.assign(3 * P, {}); pas3.assign(3 * P, -1);
                for (int q = 0; q < P; ++q)
                    for (int u = 0; u < 3; ++u) {
                        const int sl = k + 3 * q + u;
                        const Contoh& c = (u < 2) ? train[idx_pas[2 * q + u]] : neg[q];
                        isi_slot(c, T, &in[sl * T], &tg[sl * T], &w[sl * T]);
                        std::fill(&w[sl * T], &w[sl * T] + T, 0.f);        // tak menyumbang nll
                        baris_balasan(c, sl, T, item[3 * q + u]);
                        if (u < 2) pas3[3 * q + u] = 3 * q + (1 - u);
                    }
                st.loss_akum += gpu_forward_batch(m, in.data(), tg.data(), k + 3 * P, w.data());
                ambil_h_rata(m, item, H);
                int benar = 0;
                const double La = ntxent_pas(H, pas3, cfg.d_model, TAU, dH, benar);
                for (auto& x : dH) x *= LAMBDA;
                log_aux += La; log_benar += benar; log_n += 2 * P;
                sebar_rata(item, dH, cfg.d_model, baris_h, g_baris);
                backward_suntik(m, baris_h, g_baris);
            } else {
                pilih_pasangan(grup, P, SEED_AUX, st.langkah_global, idx_pas);
                baris_h.clear();
                for (int q = 0; q < 2 * P; ++q) {
                    const int sl = k + q;
                    const Contoh& c = train[idx_pas[q]];
                    isi_slot(c, T, &in[sl * T], &tg[sl * T], &w[sl * T]);
                    std::fill(&w[sl * T], &w[sl * T] + T, 0.f);          // tak menyumbang nll
                    baris_h.push_back(sl * T + c.lp - 1);
                }
                st.loss_akum += gpu_forward_batch(m, in.data(), tg.data(), k + 2 * P, w.data());
                ambil_h(m, baris_h, H);
                int benar = 0;
                const double La = ntxent(H, 2 * P, cfg.d_model, TAU, dH, benar);
                for (auto& x : dH) x *= LAMBDA;
                log_aux += La; log_benar += benar; log_n += 2 * P;
                backward_suntik(m, baris_h, dH);
            }
            st.tok_akum += n_tok;
            gpu_scale_all_grad(m, 1.0 / k);
            gpu_clip_grad_norm(m, MAX_GRAD_NORM);
            gpu_adam_step_model(m, lr, st.langkah_global + 1, WD);
            ++st.langkah_global;
            st.langkah_epoch = s + 1;
            if ((s + 1) % 1000 == 0) {
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  ep " << ep << " langkah " << (s + 1) << "/" << langkah_per_epoch << " | loss latih "
                          << std::fixed << std::setprecision(4) << st.loss_akum / std::max<long long>(1, st.tok_akum)
                          << " | lr " << std::setprecision(6) << lr << " | " << std::setprecision(1) << dt << " dtk";
                if (SELARAS)
                    std::cout << " | ntxent " << std::setprecision(3) << log_aux / std::max<long long>(1, log_n)
                              << " cocok " << std::setprecision(1) << 100.0 * log_benar / std::max<long long>(1, log_n) << "%";
                std::cout << "\n" << std::flush;
                log_aux = 0; log_benar = log_n = 0;
            }
            if ((s + 1) % SIMPAN_TIAP == 0 && s + 1 < langkah_per_epoch) {
                gpu_download_model_to_cpu(m, model_cpu);
                simpan_model(PATH_TERAKHIR, cfg, model_cpu);
                gpu_unduh_state_optimizer(m, st.opt);
                st.bobot = ambil_bobot(model_cpu);
                simpan_state(PATH_STATE, st);
            }
        }
        const double vl = val_loss(m, val, B);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "epoch " << std::setw(2) << ep << " -> loss latih balasan=" << std::fixed << std::setprecision(4)
                  << st.loss_akum / std::max<long long>(1, st.tok_akum) << ", val loss balasan=" << vl
                  << " (ppl " << std::setprecision(2) << std::exp(vl) << "), " << std::setprecision(1) << dt << " dtk\n";
        cetak_selisih(("epoch " + std::to_string(ep)).c_str());
        gpu_download_model_to_cpu(m, model_cpu);
        simpan_model(D + "_ep" + std::to_string(ep) + ".bin", cfg, model_cpu);
        if (vl < st.val_terbaik) {
            st.val_terbaik = vl;
            simpan_model(KELUAR, cfg, model_cpu);
            std::cout << "  -> TERBAIK, disimpan ke " << KELUAR << "\n";
        }
        std::cout << std::flush;
        simpan_model(PATH_TERAKHIR, cfg, model_cpu);
        gpu_unduh_state_optimizer(m, st.opt);
        st.bobot = ambil_bobot(model_cpu);
        StateSft akhir = st; akhir.epoch = ep + 1; akhir.langkah_epoch = 0; akhir.loss_akum = 0; akhir.tok_akum = 0;
        { std::ostringstream ss; ss << rng; akhir.rng_epoch = ss.str(); }
        simpan_state(PATH_STATE, akhir);
        lanjut = false;
    }
    std::cout << "=== SFT selesai === val terbaik " << std::setprecision(4) << st.val_terbaik << " -> " << KELUAR << "\n";
    return 0;
}
#endif
