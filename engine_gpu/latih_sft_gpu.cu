// SFT: fine-tune generator pada pasangan (pesan -> balasan), loss HANYA di token balasan (30 Sep 2026).
//
// KENAPA ADA
// ----------
// Uji bicara v8: ppl 22,2 -> 15,0 tapi nyambung tak bergerak (p = 0,345). Pretraining melatih
// melanjutkan aliran teks yang dipotong acak per 64 token; uji bicara memberi SATU pesan di posisi 0
// lalu meminta balasan. SFT melatih persis bentuk itu. Data: data_prep/buat_pasangan_sft.py -> buat_sft.exe.
//
// Tiap contoh = satu urutan mulai posisi 0: [pesan\r\n][balasan\r\n], dipadatkan ke jendela seq_len
// (padding token 0 di ekor; atensi kausal -> padding di BELAKANG tak memengaruhi baris sebelumnya).
// Bobot loss baris j = 1 hanya bila target j (= token j+1) termasuk balasan.
// Gradien = jumlah per contoh, dirata 1/k per batch (sama dengan train_gpu), clip 200, AdamW, cosine
// dengan warmup 100 langkah sepanjang SELURUH run.
//
// Resume: <keluar>_sft_state.bin (+ bobot <keluar>_terakhir.bin) ditulis tiap SIMPAN_TIAP langkah dan
// di akhir epoch: epoch, langkah dalam epoch, langkah global, state Adam, RNG SEBELUM shuffle epoch itu.
// Jalankan ulang perintah yang SAMA -> lanjut. Batch WAJIB sama.
//
// KONTRASTIF (2 Nov 2026, lambda > 0). Uji bicara v19/v25: menambah data tak menggerakkan "nyambung", sementara
// MMI (menghukum balasan yang peluangnya tinggi untuk pesan LAIN) konsisten menolong -- model sanggup menulis balasan
// khas tapi loss SFT tak pernah memintanya. Tiap contoh (m, r) dipasangkan dengan pesan m' contoh lain di batch yang
// sama (geser 1, lewati yang pesannya identik / kepanjangan) dan loss ditambah engsel per urutan:
//     L = sum nll(r|m) + lambda * sum max(0, n_r*margin - (nll(r|m') - nll(r|m)))
// yaitu balasan harus lebih mungkin di bawah pesannya sendiri, minimal `margin` nats per token. Satu forward untuk
// 2k urutan (k positif + negatif), loss per baris dibaca, lalu dlogits dikali bobot riil per baris (+1+lambda /
// -lambda bila engsel aktif, 1 / 0 bila tidak) sebelum backward -- tanpa forward kedua. lambda = 0 -> jalur lama persis.
// "loss latih" di log tetap nll positif per token (sebanding dengan run lama).
//
// Pakai: latih_sft_gpu.exe <ckpt_awal.bin> <keluar.bin> <train.bin> <val.bin> <epoch> <lr> <batch>
//                          [wd=0.01] [seed=1337] [maks_contoh_train=0 (semua)] [lambda=0] [margin=0]
// Keluaran: <keluar>_ep<N>.bin tiap epoch, <keluar>.bin = val terbaik, log ke stdout.
// Tiap evaluasi val juga mencetak SELISIH: rata-rata per token nll(r|m') - nll(r|m) di val (m' = pesan contoh val
// berikutnya) dan % contoh yang selisihnya > 0 -- ukuran langsung "balasan bergantung pada pesannya".
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <iomanip>
#include <limits>
#include <cstdint>
#include "gpu_transformer.cuh"
#include "gpu_berkas.cuh"
#include "gpu_acak.cuh"

constexpr int WARMUP_STEPS = 100;
constexpr double MAX_GRAD_NORM = 200.0;
constexpr int SIMPAN_TIAP = 5000;   // langkah

struct Contoh { uint16_t lp; std::vector<int> tok; };

static std::vector<Contoh> baca_sft(const std::string& path, size_t maks = 0) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "gagal buka " << path << "\n"; std::exit(1); }
    char magic[8]; f.read(magic, 8);
    if (std::string(magic, 8) != "ALSFT001") { std::cerr << path << ": bukan berkas ALSFT001\n"; std::exit(1); }
    uint32_t n; f.read(reinterpret_cast<char*>(&n), 4);
    std::vector<Contoh> out;
    out.reserve(maks ? std::min<size_t>(maks, n) : n);
    for (uint32_t i = 0; i < n; ++i) {
        uint16_t lp, lt; f.read(reinterpret_cast<char*>(&lp), 2); f.read(reinterpret_cast<char*>(&lt), 2);
        Contoh c; c.lp = lp; c.tok.resize(lt);
        for (int j = 0; j < lt; ++j) { uint16_t v; f.read(reinterpret_cast<char*>(&v), 2); c.tok[j] = v; }
        out.push_back(std::move(c));
        if (maks && out.size() >= maks) break;
    }
    return out;
}

// Isi satu slot batch (T baris) dari satu contoh. Mengembalikan jumlah baris berbobot 1.
static int isi_slot(const Contoh& c, int T, int* in, int* tg, float* w) {
    const int L = static_cast<int>(c.tok.size());
    int n = 0;
    for (int j = 0; j < T; ++j) {
        in[j] = (j < L) ? c.tok[j] : 0;
        const bool ada = (j + 1 < L);
        tg[j] = ada ? c.tok[j + 1] : 0;
        w[j] = (ada && j + 1 >= c.lp) ? 1.f : 0.f;
        n += (w[j] != 0.f);
    }
    return n;
}

// Pasangan negatif: pesan contoh `cj` + balasan contoh `ci`. false = pesannya identik atau tak muat seq_len+1.
static bool buat_negatif(const Contoh& ci, const Contoh& cj, int T, Contoh& out) {
    if (cj.lp == ci.lp && std::equal(cj.tok.begin(), cj.tok.begin() + cj.lp, ci.tok.begin())) return false;
    const int L = cj.lp + (static_cast<int>(ci.tok.size()) - ci.lp);
    if (L > T + 1) return false;
    out.lp = cj.lp;
    out.tok.assign(cj.tok.begin(), cj.tok.begin() + cj.lp);
    out.tok.insert(out.tok.end(), ci.tok.begin() + ci.lp, ci.tok.end());
    return true;
}

// Jumlah loss baris satu slot (T baris mulai slot*T).
static double jumlah_slot(const std::vector<float>& lb, int slot, int T) {
    double s = 0;
    for (int j = 0; j < T; ++j) s += lb[static_cast<size_t>(slot) * T + j];
    return s;
}

// SELISIH di val: untuk tiap contoh i, m' = pesan contoh i + n/2 (lalu +1, +2, ...) yang beda & muat. BUKAN i+1:
// contoh val berurutan berasal dari percakapan yang sama (pesan i+1 = balasan i), jadi i+1 bukan negatif -- terukur
// 2 Nov: selisih i+1 = -0,063 (balasan "lebih mungkin" di bawah pesan berikutnya = dirinya sendiri).
// rata = rata-rata (atas contoh) dari [nll(r|m') - nll(r|m)] / n_r ; positif = rata % contoh dengan selisih > 0.
static void val_selisih(GpuModel& m, const std::vector<Contoh>& val, double& rata, double& positif) {
    const int T = m.seq_len, P = m.batch / 2;
    std::vector<int> in(m.batch * T), tg(m.batch * T); std::vector<float> w(m.batch * T), lb(m.batch * T);
    double jum = 0; long long n_ok = 0, n_pos = 0;
    Contoh neg;
    for (size_t mulai = 0; mulai < val.size(); mulai += P) {
        const int k = static_cast<int>(std::min<size_t>(P, val.size() - mulai));
        std::vector<int> slot_neg(k, -1), n_r(k);
        int kn = k;
        for (int b = 0; b < k; ++b) n_r[b] = isi_slot(val[mulai + b], T, &in[b * T], &tg[b * T], &w[b * T]);
        for (int b = 0; b < k; ++b)
            for (size_t off = val.size() / 2; off < val.size() / 2 + val.size(); ++off)
                if (buat_negatif(val[mulai + b], val[(mulai + b + off) % val.size()], T, neg)) {
                    isi_slot(neg, T, &in[kn * T], &tg[kn * T], &w[kn * T]); slot_neg[b] = kn++; break;
                }
        gpu_forward_batch(m, in.data(), tg.data(), kn, w.data(), lb.data());
        for (int b = 0; b < k; ++b) {
            if (slot_neg[b] < 0 || n_r[b] == 0) continue;
            const double d = (jumlah_slot(lb, slot_neg[b], T) - jumlah_slot(lb, b, T)) / n_r[b];
            jum += d; ++n_ok; n_pos += (d > 0);
        }
    }
    rata = jum / std::max<long long>(1, n_ok);
    positif = 100.0 * n_pos / std::max<long long>(1, n_ok);
}

// Rata-rata loss (nats) per token BALASAN di seluruh set.
static double val_loss(GpuModel& m, const std::vector<Contoh>& val, int B) {
    const int T = m.seq_len;
    std::vector<int> in(B * T), tg(B * T); std::vector<float> w(B * T);
    double total = 0; long long n_tok = 0;
    for (size_t mulai = 0; mulai < val.size(); mulai += B) {
        int k = static_cast<int>(std::min<size_t>(B, val.size() - mulai));
        for (int b = 0; b < k; ++b) n_tok += isi_slot(val[mulai + b], T, &in[b * T], &tg[b * T], &w[b * T]);
        total += gpu_forward_batch(m, in.data(), tg.data(), k, w.data());
    }
    return total / std::max<long long>(1, n_tok);
}

struct StateSft {
    int epoch = 1, langkah_epoch = 0, langkah_global = 0;
    double loss_akum = 0; long long tok_akum = 0;
    double val_terbaik = std::numeric_limits<double>::infinity();
    std::string rng_epoch;
    std::vector<double> opt;
    // ALSFTST2 (audit 13 Okt 2026): bobot model DI DALAM state atomik -- dulu hanya di _terakhir.bin yang ditulis
    // sebelum state, jadi proses mati di antara keduanya meninggalkan bobot BARU + state LAMA. Kosong = ALSFTST1.
    std::vector<double> bobot;
};
static void simpan_state(const std::string& path, const StateSft& s) {
    std::ofstream f(path + ".tmp", std::ios::binary);
    f.write("ALSFTST2", 8);
    f.write(reinterpret_cast<const char*>(&s.epoch), 4);
    f.write(reinterpret_cast<const char*>(&s.langkah_epoch), 4);
    f.write(reinterpret_cast<const char*>(&s.langkah_global), 4);
    f.write(reinterpret_cast<const char*>(&s.loss_akum), 8);
    f.write(reinterpret_cast<const char*>(&s.tok_akum), 8);
    f.write(reinterpret_cast<const char*>(&s.val_terbaik), 8);
    uint32_t lr = static_cast<uint32_t>(s.rng_epoch.size());
    f.write(reinterpret_cast<const char*>(&lr), 4); f.write(s.rng_epoch.data(), lr);
    uint64_t no = s.opt.size();
    f.write(reinterpret_cast<const char*>(&no), 8);
    f.write(reinterpret_cast<const char*>(s.opt.data()), sizeof(double) * no);
    uint64_t nb = s.bobot.size();
    f.write(reinterpret_cast<const char*>(&nb), 8);
    f.write(reinterpret_cast<const char*>(s.bobot.data()), sizeof(double) * nb);
    f.flush();
    const bool ok = static_cast<bool>(f);
    f.close();
    // Audit 8 Des: dulu gagal tulis tak dicek dan remove+rename meninggalkan celah tanpa state sama sekali.
    if (!ok) { std::cerr << "!! gagal menulis " << path << ".tmp -- state lama TIDAK diubah\n"; return; }
    ganti_atomik(path + ".tmp", path);
}
static bool muat_state(const std::string& path, StateSft& s) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8]; f.read(magic, 8);
    const std::string mg(magic, 8);
    if (mg != "ALSFTST1" && mg != "ALSFTST2") return false;
    f.read(reinterpret_cast<char*>(&s.epoch), 4);
    f.read(reinterpret_cast<char*>(&s.langkah_epoch), 4);
    f.read(reinterpret_cast<char*>(&s.langkah_global), 4);
    f.read(reinterpret_cast<char*>(&s.loss_akum), 8);
    f.read(reinterpret_cast<char*>(&s.tok_akum), 8);
    f.read(reinterpret_cast<char*>(&s.val_terbaik), 8);
    uint32_t lr = 0; f.read(reinterpret_cast<char*>(&lr), 4);
    if (!f || lr == 0 || lr > (1u << 20)) return false;            // audit 8 Des: batas kewarasan sebelum alokasi
    s.rng_epoch.resize(lr); f.read(&s.rng_epoch[0], lr);
    uint64_t no = 0; f.read(reinterpret_cast<char*>(&no), 8);
    if (!f || no == 0 || no > (1ULL << 32)) return false;
    s.opt.resize(no); f.read(reinterpret_cast<char*>(s.opt.data()), sizeof(double) * no);
    if (mg == "ALSFTST2") {
        uint64_t nb = 0; f.read(reinterpret_cast<char*>(&nb), 8);
        if (!f || nb == 0 || nb > (1ULL << 32)) return false;
        s.bobot.resize(nb); f.read(reinterpret_cast<char*>(s.bobot.data()), sizeof(double) * nb);
    }
    return static_cast<bool>(f);
}

static std::string dasar(const std::string& p) {
    return (p.size() > 4 && p.substr(p.size() - 4) == ".bin") ? p.substr(0, p.size() - 4) : p;
}

int main(int argc, char** argv) {
    if (argc < 8) {
        std::cerr << "pakai: latih_sft_gpu.exe <ckpt_awal.bin> <keluar.bin> <train.bin> <val.bin> <epoch> <lr> <batch> "
                     "[wd=0.01] [seed=1337] [maks_contoh_train=0] [lambda=0] [margin=0]\n";
        return 1;
    }
    const std::string AWAL = argv[1], KELUAR = argv[2], PATH_TRAIN = argv[3], PATH_VAL = argv[4];
    const int EPOCH = std::stoi(argv[5]);
    const double LR = std::stod(argv[6]);
    const int B = std::stoi(argv[7]);
    const double WD = (argc >= 9) ? std::stod(argv[8]) : 0.01;
    const unsigned SEED = (argc >= 10) ? static_cast<unsigned>(std::stoul(argv[9])) : 1337u;
    const size_t MAKS = (argc >= 11) ? static_cast<size_t>(std::stoull(argv[10])) : 0;
    const double LAMBDA = (argc >= 12) ? std::stod(argv[11]) : 0.0;
    const double MARGIN = (argc >= 13) ? std::stod(argv[12]) : 0.0;
    const bool KONTRAS = LAMBDA > 0;
    const std::string D = dasar(KELUAR);
    const std::string PATH_STATE = D + "_sft_state.bin", PATH_TERAKHIR = D + "_terakhir.bin";

    std::mt19937 rng(SEED);
    StateSft st;
    std::cout << "versi exe: " << ALICE_VERSI << "\n";
    bool lanjut = muat_state(PATH_STATE, st);
    // Audit 8 Des: JANGAN diam-diam mulai ulang dari ckpt_awal bila ada jejak run sebelumnya -- itu menimpa hasilnya.
    //  - state ada tapi tak terbaca (rusak/terpotong) -> berhenti;
    //  - state tak ada tapi _terakhir.bin / state.tmp ada -> run sebelumnya kehilangan state -> berhenti.
    // Mulai ulang yang disengaja: pindahkan/hapus berkas-berkas itu dulu.
    if (!lanjut && (berkas_ada(PATH_STATE) || berkas_ada(PATH_STATE + ".tmp") || berkas_ada(PATH_TERAKHIR))) {
        std::cerr << "!! ada jejak run sebelumnya (" << PATH_STATE << " tak terbaca, atau .tmp / " << PATH_TERAKHIR
                  << " tanpa state). Menolak mulai ulang diam-diam. Pulihkan state (mis. ganti nama .tmp) atau pindahkan "
                     "berkas-berkas itu bila memang ingin mulai dari awal.\n";
        return 1;
    }
    ModelConfig cfg{};
    ModelTransformer model_cpu;
    const std::string sumber = lanjut ? PATH_TERAKHIR : AWAL;
    if (!muat_model(sumber, cfg, model_cpu, rng)) { std::cerr << "gagal muat " << sumber << "\n"; return 1; }
    // State ALSFTST2 membawa bobotnya sendiri -> pakai itu (_terakhir.bin bisa lebih baru dari state).
    if (lanjut && !st.bobot.empty()) {
        if (!pasang_bobot(model_cpu, st.bobot)) { std::cerr << "bobot di state tak cocok dengan " << sumber << "\n"; return 1; }
        std::cout << "bobot dipulihkan dari state (" << st.bobot.size() << " parameter)\n";
    }

    auto train = baca_sft(PATH_TRAIN, MAKS);
    auto val = baca_sft(PATH_VAL);
    for (auto* set : {&train, &val})
        for (auto& c : *set)
            if (static_cast<int>(c.tok.size()) > cfg.seq_len + 1) { std::cerr << "contoh lebih panjang dari seq_len+1\n"; return 1; }
    const int T = cfg.seq_len;
    const int langkah_per_epoch = static_cast<int>((train.size() + B - 1) / B);
    const int total_langkah = EPOCH * langkah_per_epoch;

    // Kapasitas 2B: kontras butuh slot negatif; val_selisih memakai separuh kapasitas untuk positif.
    const int KAP = 2 * B;
    GpuModel m = buat_gpu_model(cfg, KAP);
    for (int l = 0; l < cfg.n_layer; ++l) m.blocks.push_back(buat_gpu_block(cfg.d_model, cfg.n_head, cfg.d_ff, T, KAP));
    gpu_upload_model_from_cpu(m, model_cpu);
    long long n_param = 0;
    for (auto& p : daftar_parameter(model_cpu)) n_param += static_cast<long long>(p->nilai.size());

    std::cout << "SFT: awal=" << AWAL << " (" << n_param << " param, d_model " << cfg.d_model << ", " << cfg.n_layer
              << " lapis) | train " << train.size() << " contoh | val " << val.size() << " contoh\n"
              << "epoch=" << EPOCH << " lr=" << LR << " batch=" << B << " wd=" << WD << " seed=" << SEED
              << " | " << langkah_per_epoch << " langkah/epoch, total " << total_langkah << "\n";
    if (KONTRAS) std::cout << "KONTRASTIF: lambda=" << LAMBDA << " margin=" << MARGIN << " nats/token\n";
    std::cout << std::flush;
    auto cetak_selisih = [&](const char* label) {
        double rata, positif;
        val_selisih(m, val, rata, positif);
        std::cout << "  " << label << " selisih val nll(r|m')-nll(r|m) = " << std::fixed << std::setprecision(4) << rata
                  << " nats/token | lebih mungkin di pesan sendiri: " << std::setprecision(1) << positif << "%\n" << std::flush;
    };

    if (lanjut) {
        if (!gpu_unggah_state_optimizer(m, st.opt)) { std::cerr << "state optimizer tak cocok ukurannya\n"; return 1; }
        std::cout << std::fixed;   // audit 8 Des: cabang non-lanjut memasang ini lewat cetak val epoch 0; dulu log resume kehilangan desimal
        std::cout << "LANJUT dari state: epoch " << st.epoch << " langkah " << st.langkah_epoch << "/" << langkah_per_epoch
                  << " (global " << st.langkah_global << ")\n" << std::flush;
    } else {
        gpu_reset_optimizer_state(m);
        double v0 = val_loss(m, val, B);
        std::cout << "epoch  0 (sebelum SFT) -> val loss balasan=" << std::fixed << std::setprecision(4) << v0
                  << " (ppl " << std::setprecision(2) << std::exp(v0) << ")\n" << std::flush;
        cetak_selisih("epoch  0");
    }

    std::vector<int> urutan(train.size());
    std::vector<int> in(KAP * T), tg(KAP * T); std::vector<float> w(KAP * T), lb(KAP * T), skala(KAP * T);
    Contoh neg;
    long long log_aktif = 0, log_pasang = 0; double log_selisih = 0;   // statistik engsel sejak log terakhir
    for (int ep = st.epoch; ep <= EPOCH; ++ep) {
        auto t0 = std::chrono::steady_clock::now();
        if (lanjut && ep == st.epoch) { std::istringstream ss(st.rng_epoch); ss >> rng; }
        else { std::ostringstream ss; ss << rng; st.rng_epoch = ss.str(); st.langkah_epoch = 0; st.loss_akum = 0; st.tok_akum = 0; }
        std::iota(urutan.begin(), urutan.end(), 0);
        acak_urutan(urutan, rng);
        st.epoch = ep;

        for (int s = st.langkah_epoch; s < langkah_per_epoch; ++s) {
            const size_t mulai = static_cast<size_t>(s) * B;
            const int k = static_cast<int>(std::min<size_t>(B, train.size() - mulai));
            long long n_tok = 0;
            std::vector<int> n_r(k), slot_neg(k, -1);
            for (int b = 0; b < k; ++b) n_tok += n_r[b] = isi_slot(train[urutan[mulai + b]], T, &in[b * T], &tg[b * T], &w[b * T]);
            const double lr = lr_cosine_dengan_warmup(LR, st.langkah_global, WARMUP_STEPS, total_langkah);
            if (!KONTRAS) {
                st.loss_akum += gpu_forward_batch(m, in.data(), tg.data(), k, w.data());
            } else {
                // Negatif: pesan contoh berikutnya di batch (geser 1, 2, ...) + balasan contoh ini.
                int kn = k;
                for (int b = 0; b < k; ++b)
                    for (int off = 1; off < k; ++off)
                        if (buat_negatif(train[urutan[mulai + b]], train[urutan[mulai + (b + off) % k]], T, neg)) {
                            isi_slot(neg, T, &in[kn * T], &tg[kn * T], &w[kn * T]); slot_neg[b] = kn++; break;
                        }
                gpu_forward_batch(m, in.data(), tg.data(), kn, w.data(), lb.data());
                std::fill(skala.begin(), skala.begin() + static_cast<size_t>(kn) * T, 1.f);
                for (int b = 0; b < k; ++b) {
                    const double nll_pos = jumlah_slot(lb, b, T);
                    st.loss_akum += nll_pos;
                    if (slot_neg[b] < 0 || n_r[b] == 0) continue;
                    const double d = (jumlah_slot(lb, slot_neg[b], T) - nll_pos) / n_r[b];
                    const bool aktif = d < MARGIN;
                    ++log_pasang; log_aktif += aktif; log_selisih += d;
                    const float sp = aktif ? static_cast<float>(1.0 + LAMBDA) : 1.f;
                    const float sn = aktif ? static_cast<float>(-LAMBDA) : 0.f;
                    for (int j = 0; j < T; ++j) { skala[b * T + j] = sp; skala[slot_neg[b] * T + j] = sn; }
                }
                gpu_skala_dlogits_baris(m, skala.data());
            }
            st.tok_akum += n_tok;
            gpu_backward(m, true);
            gpu_scale_all_grad(m, 1.0 / k);
            #ifdef GK_TUNDA
            gpu_clip_grad_norm_tunda(m, MAX_GRAD_NORM);   // K4: tanpa sinkronisasi (normanya memang tak dipakai di sini)
#else
            gpu_clip_grad_norm(m, MAX_GRAD_NORM);
#endif
            gpu_adam_step_model(m, lr, st.langkah_global + 1, WD);
            ++st.langkah_global;
            st.langkah_epoch = s + 1;
            if ((s + 1) % 1000 == 0) {
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  ep " << ep << " langkah " << (s + 1) << "/" << langkah_per_epoch << " | loss latih "
                          << std::setprecision(4) << st.loss_akum / std::max<long long>(1, st.tok_akum)
                          << " | lr " << std::setprecision(6) << lr << " | " << std::setprecision(1) << dt << " dtk";
                if (KONTRAS)
                    std::cout << " | engsel aktif " << std::setprecision(1) << 100.0 * log_aktif / std::max<long long>(1, log_pasang)
                              << "% selisih " << std::setprecision(3) << log_selisih / std::max<long long>(1, log_pasang);
                std::cout << "\n" << std::flush;
                log_aktif = log_pasang = 0; log_selisih = 0;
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
        // State akhir-epoch: epoch berikut mulai dari langkah 0 dengan RNG sesudah shuffle ini.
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
