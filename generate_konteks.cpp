// generate_ringan -- generate teks KHUSUS INFERENSI (27 Okt 2026). Pengganti hemat generate.exe.
//
// KENAPA ADA. generate.exe memakai mesin autodiff training (engine/tensor.hpp): tiap Tensor membawa `nilai` DAN
// `grad` (FP64), dan proyeksi keluaran membuat transpos embedding baru (nilai+grad lagi) SETIAP token. Terukur
// 27 Okt: RAM puncak ~40 MB + ~3x ukuran berkas bobot (d464: 248,5 MB untuk bobot 68 MB). Selain itu seluruh
// jendela dihitung ulang tiap token.
//
// Di sini: bobot disimpan SEKALI, tanpa gradien; cache K/V per lapis (satu baris baru per token selama jendela
// belum penuh); bobot boleh FP32 (separuh memori) sementara SEMUA akumulasi tetap double.
//
// KESETARAAN. Mode `f64` dirancang BIT-IDENTIK dengan generate.exe: urutan penjumlahan per elemen sama persis
// dengan matmul/softmax/layer_norm_baris di tensor.hpp; posisi tertutup mask (-1e9) menyumbang exp(..)=0 eksak di
// sana, jadi melewatinya tidak mengubah hasil; baris t kausal hanya bergantung pada baris <= t, jadi cache K/V
// memberi angka yang sama dengan hitung ulang penuh. Begitu jendela penuh dan bergeser (posisi berubah), jendela
// dihitung ulang penuh -- sama seperti generate.exe. Mode `f32` (bawaan) hanya membulatkan BOBOT ke float.
//
// Pakai (argumen 1-7 SAMA dengan generate.exe):
//   generate_ringan [prompt] [token] [ckpt] [vocab] [suhu] [top_p] [seed] [f32|f64]
//
// generate_konteks (17 Nov 2026, uji bicara pilot C): SALINAN generate_ringan + argumen ke-9 opsional [konteks].
// Bila ada & tak kosong: buffer = encode(konteks + "\r\n") + encode(prompt) -- tiap bagian ditokenisasi TERPISAH,
// persis buat_sft_konteks.exe saat training. Tanpa argumen ke-9 = generate_ringan byte demi byte (diverifikasi).
// Keluaran: kepala sama, lalu decode(buffer) -- yang diawali konteks CRLF bila konteks dipakai.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "engine/model.hpp"   // hanya untuk ModelConfig (tata letak kepala berkas checkpoint)
#include "tokenizer/bpe.hpp"

template <class W>
struct Blok {
    std::vector<W> W_o, ln1_g, ln1_b, ln2_g, ln2_b, W_ff1, b_ff1, W_ff2, b_ff2;
    std::vector<std::vector<W>> W_q, W_k, W_v;  // per head, [d_model x d_head]
};

template <class W>
struct Model {
    ModelConfig cfg{};
    std::vector<W> emb, pos, lnf_g, lnf_b, b_out;
    std::vector<Blok<W>> blok;
};

// Baca n double dari berkas berurutan (urutan daftar_parameter), simpan sebagai W. Dibaca per potongan supaya
// tidak ada salinan double seukuran model.
template <class W>
static bool baca(std::ifstream& f, std::vector<W>& out, size_t n) {
    out.resize(n);
    std::vector<double> buf(std::min<size_t>(n, 1 << 16));
    size_t i = 0;
    while (i < n) {
        size_t k = std::min(buf.size(), n - i);
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(k * sizeof(double)));
        if (!f) return false;
        for (size_t j = 0; j < k; ++j) out[i + j] = static_cast<W>(buf[j]);
        i += k;
    }
    return true;
}

template <class W>
static bool muat(const std::string& path, Model<W>& m) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.read(reinterpret_cast<char*>(&m.cfg), sizeof(m.cfg));
    const ModelConfig& c = m.cfg;
    const size_t V = c.vocab_size, D = c.d_model, L = c.seq_len, F = c.d_ff, H = c.n_head, DH = D / H;
    // Cek ukuran berkas -- sama dengan muat_model (tanpa ini berkas beda arsitektur terbaca bergeser diam-diam).
    long long diharap = static_cast<long long>(sizeof(ModelConfig)) +
        static_cast<long long>(sizeof(double)) * (V * D + L * D + 2 * D + V +
            c.n_layer * (D * D + 4 * D + D * F + F + F * D + D + 3 * H * D * DH));
    f.seekg(0, std::ios::end);
    if (static_cast<long long>(f.tellg()) != diharap) {
        std::cerr << "Checkpoint " << path << " ukurannya tak cocok dengan arsitekturnya (" << f.tellg()
                  << " lawan " << diharap << " byte).\n";
        return false;
    }
    f.seekg(sizeof(ModelConfig), std::ios::beg);
    bool ok = baca(f, m.emb, V * D) && baca(f, m.pos, L * D) && baca(f, m.lnf_g, D) && baca(f, m.lnf_b, D) &&
              baca(f, m.b_out, V);
    m.blok.resize(c.n_layer);
    for (auto& b : m.blok) {
        ok = ok && baca(f, b.W_o, D * D) && baca(f, b.ln1_g, D) && baca(f, b.ln1_b, D) && baca(f, b.ln2_g, D) &&
             baca(f, b.ln2_b, D) && baca(f, b.W_ff1, D * F) && baca(f, b.b_ff1, F) && baca(f, b.W_ff2, F * D) &&
             baca(f, b.b_ff2, D);
        b.W_q.resize(H); b.W_k.resize(H); b.W_v.resize(H);
        for (auto& w : b.W_q) ok = ok && baca(f, w, D * DH);
        for (auto& w : b.W_k) ok = ok && baca(f, w, D * DH);
        for (auto& w : b.W_v) ok = ok && baca(f, w, D * DH);
    }
    return ok;
}

// x[1 x k] * w[k x n] -> out[n]; urutan p naik, sama dengan matmul() tensor.hpp.
template <class W>
static void kali_vm(const double* x, const W* w, double* out, int k, int n) {
    // Tiap out[j] dihitung satu thread dengan urutan p naik -> hasil identik berapa pun jumlah thread.
    #pragma omp parallel for if(1LL * k * n >= 200000)
    for (int j = 0; j < n; ++j) {
        double s = 0.0;
        for (int p = 0; p < k; ++p) s += x[p] * static_cast<double>(w[static_cast<size_t>(p) * n + j]);
        out[j] = s;
    }
}

// Rumus & urutan identik layer_norm_baris.
template <class W>
static void layer_norm(const double* a, const W* g, const W* b, double* out, int n) {
    const double eps = 1e-5;
    double mean = 0.0;
    for (int j = 0; j < n; ++j) mean += a[j];
    mean /= n;
    double var = 0.0;
    for (int j = 0; j < n; ++j) { double d = a[j] - mean; var += d * d; }
    var /= n;
    double invstd = 1.0 / std::sqrt(var + eps);
    for (int j = 0; j < n; ++j) out[j] = static_cast<double>(g[j]) * ((a[j] - mean) * invstd) + static_cast<double>(b[j]);
}

template <class W>
struct Mesin {
    const Model<W>& m;
    int D, H, DH, F, L, V;
    // cache[lapis][head]: K dan V per posisi [L x DH]
    std::vector<std::vector<std::vector<double>>> K, Vc;
    int n_cache = 0;

    explicit Mesin(const Model<W>& model) : m(model) {
        const ModelConfig& c = m.cfg;
        D = c.d_model; H = c.n_head; DH = D / H; F = c.d_ff; L = c.seq_len; V = c.vocab_size;
        K.assign(c.n_layer, std::vector<std::vector<double>>(H, std::vector<double>(static_cast<size_t>(L) * DH)));
        Vc = K;
    }

    // Proses token `tok` di posisi t = n_cache (dalam jendela); bila `logit` != null isi logit kosakata.
    void langkah(int tok, std::vector<double>* logit) {
        const int t = n_cache;
        std::vector<double> x(D), xn(D), q(DH), kk(DH), vv(DH), gab(D), ao(D), x2(D), x2n(D), hid(F), ff(D);
        for (int j = 0; j < D; ++j)
            x[j] = static_cast<double>(m.emb[static_cast<size_t>(tok) * D + j]) + static_cast<double>(m.pos[static_cast<size_t>(t) * D + j]);
        const double skala = 1.0 / std::sqrt(static_cast<double>(DH));
        std::vector<double> skor(t + 1);
        for (size_t l = 0; l < m.blok.size(); ++l) {
            const Blok<W>& b = m.blok[l];
            layer_norm(x.data(), b.ln1_g.data(), b.ln1_b.data(), xn.data(), D);
            for (int h = 0; h < H; ++h) {
                kali_vm(xn.data(), b.W_q[h].data(), q.data(), D, DH);
                kali_vm(xn.data(), b.W_k[h].data(), &K[l][h][static_cast<size_t>(t) * DH], D, DH);
                kali_vm(xn.data(), b.W_v[h].data(), &Vc[l][h][static_cast<size_t>(t) * DH], D, DH);
                // skor = (Q K^T) * skala  (+ mask 0 untuk j <= t; j > t menyumbang exp(..)=0 eksak di tensor.hpp)
                double maxv = 0.0;
                for (int j = 0; j <= t; ++j) {
                    double s = 0.0;
                    const double* kj = &K[l][h][static_cast<size_t>(j) * DH];
                    for (int p = 0; p < DH; ++p) s += q[p] * kj[p];
                    skor[j] = s * skala + 0.0;
                    maxv = (j == 0) ? skor[j] : std::max(maxv, skor[j]);
                }
                double jumlah = 0.0;
                for (int j = 0; j <= t; ++j) { skor[j] = std::exp(skor[j] - maxv); jumlah += skor[j]; }
                for (int j = 0; j <= t; ++j) skor[j] /= jumlah;
                for (int d = 0; d < DH; ++d) {
                    double s = 0.0;
                    for (int j = 0; j <= t; ++j) s += skor[j] * Vc[l][h][static_cast<size_t>(j) * DH + d];
                    gab[h * DH + d] = s;
                }
            }
            kali_vm(gab.data(), b.W_o.data(), ao.data(), D, D);
            for (int j = 0; j < D; ++j) x2[j] = x[j] + ao[j];
            layer_norm(x2.data(), b.ln2_g.data(), b.ln2_b.data(), x2n.data(), D);
            kali_vm(x2n.data(), b.W_ff1.data(), hid.data(), D, F);
            for (int j = 0; j < F; ++j) { double v = hid[j] + static_cast<double>(b.b_ff1[j]); hid[j] = v > 0.0 ? v : 0.0; }
            kali_vm(hid.data(), b.W_ff2.data(), ff.data(), F, D);
            for (int j = 0; j < D; ++j) x[j] = x2[j] + (ff[j] + static_cast<double>(b.b_ff2[j]));
        }
        ++n_cache;
        if (!logit) return;
        layer_norm(x.data(), m.lnf_g.data(), m.lnf_b.data(), xn.data(), D);
        logit->resize(V);
        #pragma omp parallel for
        for (int j = 0; j < V; ++j) {   // proyeksi tied: xn * emb^T, urutan p naik
            double s = 0.0;
            const W* e = &m.emb[static_cast<size_t>(j) * D];
            for (int p = 0; p < D; ++p) s += xn[p] * static_cast<double>(e[p]);
            (*logit)[j] = s + static_cast<double>(m.b_out[j]);
        }
    }

    // Seluruh jendela sekaligus, lapis demi lapis, baris-baris PARALEL (prompt awal & tiap kali jendela bergeser).
    // Operasi per baris SAMA dengan langkah() -- hanya urutan antar-baris yang berbeda, jadi angkanya identik.
    void penuh(const std::vector<int>& jd, std::vector<double>& logit) {
        const int T = static_cast<int>(jd.size());
        const size_t TD = static_cast<size_t>(T) * D;
        std::vector<double> X(TD), Xn(TD), G(TD), X2(TD), X2n(TD), Hd(static_cast<size_t>(T) * F);
        const double skala = 1.0 / std::sqrt(static_cast<double>(DH));
        #pragma omp parallel for
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < D; ++j)
                X[t * D + j] = static_cast<double>(m.emb[static_cast<size_t>(jd[t]) * D + j]) +
                               static_cast<double>(m.pos[static_cast<size_t>(t) * D + j]);
        for (size_t l = 0; l < m.blok.size(); ++l) {
            const Blok<W>& b = m.blok[l];
            #pragma omp parallel for
            for (int t = 0; t < T; ++t) layer_norm(&X[t * D], b.ln1_g.data(), b.ln1_b.data(), &Xn[t * D], D);
            #pragma omp parallel for
            for (int i = 0; i < T * H; ++i) {
                int t = i / H, h = i % H;
                kali_vm(&Xn[t * D], b.W_k[h].data(), &K[l][h][static_cast<size_t>(t) * DH], D, DH);
                kali_vm(&Xn[t * D], b.W_v[h].data(), &Vc[l][h][static_cast<size_t>(t) * DH], D, DH);
            }
            #pragma omp parallel for
            for (int i = 0; i < T * H; ++i) {
                int t = i / H, h = i % H;
                std::vector<double> q(DH), skor(t + 1);
                kali_vm(&Xn[t * D], b.W_q[h].data(), q.data(), D, DH);
                double maxv = 0.0;
                for (int j = 0; j <= t; ++j) {
                    double s = 0.0;
                    const double* kj = &K[l][h][static_cast<size_t>(j) * DH];
                    for (int p = 0; p < DH; ++p) s += q[p] * kj[p];
                    skor[j] = s * skala + 0.0;
                    maxv = (j == 0) ? skor[j] : std::max(maxv, skor[j]);
                }
                double jumlah = 0.0;
                for (int j = 0; j <= t; ++j) { skor[j] = std::exp(skor[j] - maxv); jumlah += skor[j]; }
                for (int j = 0; j <= t; ++j) skor[j] /= jumlah;
                for (int d = 0; d < DH; ++d) {
                    double s = 0.0;
                    for (int j = 0; j <= t; ++j) s += skor[j] * Vc[l][h][static_cast<size_t>(j) * DH + d];
                    G[t * D + h * DH + d] = s;
                }
            }
            #pragma omp parallel for
            for (int t = 0; t < T; ++t) {
                std::vector<double> ao(D), ff(D);
                kali_vm(&G[t * D], b.W_o.data(), ao.data(), D, D);
                for (int j = 0; j < D; ++j) X2[t * D + j] = X[t * D + j] + ao[j];
                layer_norm(&X2[t * D], b.ln2_g.data(), b.ln2_b.data(), &X2n[t * D], D);
                double* hid = &Hd[static_cast<size_t>(t) * F];
                kali_vm(&X2n[t * D], b.W_ff1.data(), hid, D, F);
                for (int j = 0; j < F; ++j) { double v = hid[j] + static_cast<double>(b.b_ff1[j]); hid[j] = v > 0.0 ? v : 0.0; }
                kali_vm(hid, b.W_ff2.data(), ff.data(), F, D);
                for (int j = 0; j < D; ++j) X[t * D + j] = X2[t * D + j] + (ff[j] + static_cast<double>(b.b_ff2[j]));
            }
        }
        n_cache = T;
        std::vector<double> xn(D);
        layer_norm(&X[static_cast<size_t>(T - 1) * D], m.lnf_g.data(), m.lnf_b.data(), xn.data(), D);
        logit.resize(V);
        #pragma omp parallel for
        for (int j = 0; j < V; ++j) {
            double s = 0.0;
            const W* e = &m.emb[static_cast<size_t>(j) * D];
            for (int p = 0; p < D; ++p) s += xn[p] * static_cast<double>(e[p]);
            logit[j] = s + static_cast<double>(m.b_out[j]);
        }
    }

    // Logit token terakhir jendela. Selama jendela hanya bertambah di ujung, cukup proses token baru; begitu
    // bergeser (posisi berubah) hitung ulang seluruh jendela -- sama dengan generate.exe.
    void logit_jendela(const std::vector<int>& jendela, bool bergeser, std::vector<double>& logit) {
        if (bergeser) n_cache = 0;
        if (n_cache == 0 && jendela.size() > 1) { penuh(jendela, logit); return; }
        for (int i = n_cache; i < static_cast<int>(jendela.size()); ++i)
            langkah(jendela[i], i + 1 == static_cast<int>(jendela.size()) ? &logit : nullptr);
    }
};

// generate.exe memanggil buat_model() di dalam muat_model() DENGAN RNG sampling yang sama: bobot acak awal (yang
// lalu ditimpa checkpoint) menghabiskan ~9 jt bilangan acak SEBELUM sampling dimulai. Supaya seed yang sama memberi
// teks yang sama, konsumsi itu ditiru persis (distribusi & urutan sama dengan buat_model/buat_block), tanpa
// menyimpan apa pun. Ketahuan 27 Okt: logit identik 0,0 tapi teks beda di 120/120 kasus.
static void lewati_init_acak(const ModelConfig& c, std::mt19937& rng) {
    auto lewati = [&](long long n, double skala) {
        std::uniform_real_distribution<double> acak(-skala, skala);
        for (long long i = 0; i < n; ++i) (void)acak(rng);
    };
    const int DH = c.d_model / c.n_head;
    const double s = 0.1;   // skala tak memengaruhi jumlah bilangan acak yang terpakai
    lewati(1LL * c.vocab_size * c.d_model, 0.1);   // emb_karakter (buat_parameter_acak, skala bawaan)
    lewati(1LL * c.seq_len * c.d_model, 0.1);      // emb_posisi
    for (int l = 0; l < c.n_layer; ++l) {
        for (int h = 0; h < c.n_head; ++h)
            for (int r = 0; r < 3; ++r) lewati(1LL * c.d_model * DH, s);   // W_q, W_k, W_v head h
        lewati(1LL * c.d_model * c.d_model, s);    // W_o
        lewati(1LL * c.d_model * c.d_ff, s);       // W_ff1
        lewati(1LL * c.d_ff * c.d_model, s);       // W_ff2
    }
}

template <class W>
static int jalan(int argc, char** argv) {
    const std::string VOCAB_PATH = (argc >= 5) ? argv[4] : "data/vocab_wiki.bpe";
    std::string prompt = (argc >= 2) ? argv[1] : "Indonesia";
    int panjang_token = (argc >= 3) ? std::atoi(argv[2]) : 80;
    const std::string CHECKPOINT_PATH = (argc >= 4) ? argv[3] : "checkpoints/model.bin";
    const double SUHU = (argc >= 6) ? std::atof(argv[5]) : 1.0;
    const double TOP_P = (argc >= 7) ? std::atof(argv[6]) : 1.0;
    std::mt19937 rng = (argc >= 8) ? std::mt19937(static_cast<unsigned>(std::stoul(argv[7])))
                                    : std::mt19937(std::random_device{}());
    if (SUHU <= 0.0 || TOP_P <= 0.0 || TOP_P > 1.0) { std::cerr << "suhu harus > 0 dan top_p di (0, 1]\n"; return 1; }

    Model<W> m;
    if (!muat(CHECKPOINT_PATH, m)) {
        std::cerr << "Gak ada checkpoint di " << CHECKPOINT_PATH
                  << " -- jalankan train.cpp dulu buat hasilkan checkpoint.\n";
        return 1;
    }
    std::ifstream cek_vocab(VOCAB_PATH, std::ios::binary);
    if (!cek_vocab) { std::cerr << "Gak ada vocab di " << VOCAB_PATH << "\n"; return 1; }
    bpe::BPEVocab vocab = bpe::muat_vocab(VOCAB_PATH);
    const ModelConfig& cfg = m.cfg;
    lewati_init_acak(cfg, rng);
    if (static_cast<int>(vocab.id_ke_bytes.size()) != cfg.vocab_size) {
        std::cerr << "Vocab (" << vocab.id_ke_bytes.size() << " token) gak cocok sama checkpoint ("
                  << cfg.vocab_size << " token) -- checkpoint ini kayaknya dilatih pakai vocab beda.\n";
        return 1;
    }
    // Kepala keluaran SAMA dengan generate.exe -- uji_bicara.py memotong di "(N token)" + baris kosong.
    std::cout << "Arsitektur: n_layer=" << cfg.n_layer << ", d_model=" << cfg.d_model << ", n_head=" << cfg.n_head
              << ", d_ff=" << cfg.d_ff << ", seq_len=" << cfg.seq_len << ", vocab=" << cfg.vocab_size << "\n";
    std::cout << "Sampling: suhu=" << SUHU << ", top_p=" << TOP_P << "\n";
    std::cout << "Prompt: \"" << prompt << "\" (" << panjang_token << " token)\n\n";

    // Pengambilan sampel: SALINAN generate_teks (generate_util.hpp) baris demi baris.
    std::vector<bpe::TokenId> buffer = bpe::encode(prompt, vocab);
    if (argc >= 10 && argv[9][0] != '\0') {
        std::vector<bpe::TokenId> tk = bpe::encode(std::string(argv[9]) + "\r\n", vocab);
        tk.insert(tk.end(), buffer.begin(), buffer.end());
        buffer.swap(tk);
    }
    Mesin<W> mesin(m);
    std::vector<double> logit;
    for (int langkah = 0; langkah < panjang_token; ++langkah) {
        int awal = static_cast<int>(buffer.size()) - std::min<int>(cfg.seq_len, static_cast<int>(buffer.size()));
        std::vector<int> jendela(buffer.begin() + awal, buffer.end());
        // awal > 0: jendela penuh & bergeser satu token -> semua posisi berubah -> hitung ulang penuh.
        mesin.logit_jendela(jendela, awal > 0, logit);
        const int n = cfg.vocab_size;
        double maxv = logit[0] / SUHU;
        for (int j = 1; j < n; ++j) maxv = std::max(maxv, logit[j] / SUHU);
        std::vector<double> probs(n);
        double jumlah = 0.0;
        for (int j = 0; j < n; ++j) { probs[j] = std::exp(logit[j] / SUHU - maxv); jumlah += probs[j]; }
        for (double& p : probs) p /= jumlah;
        if (TOP_P < 1.0) {
            std::vector<int> idx(n);
            for (int j = 0; j < n; ++j) idx[j] = j;
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return probs[a] > probs[b]; });
            double kum = 0.0;
            int simpan = 0;
            while (simpan < n && kum < TOP_P) kum += probs[idx[simpan++]];
            for (int k = simpan; k < n; ++k) probs[idx[k]] = 0.0;
        }
        std::discrete_distribution<int> dist(probs.begin(), probs.end());
        buffer.push_back(dist(rng));
    }
    std::cout << bpe::decode(buffer, vocab) << "\n";
    return 0;
}

int main(int argc, char** argv) {
    const std::string presisi = (argc >= 9) ? argv[8] : "f32";
    if (presisi == "f64") return jalan<double>(argc, argv);
    if (presisi == "f32") return jalan<float>(argc, argv);
    std::cerr << "presisi harus f32 atau f64\n";
    return 1;
}
