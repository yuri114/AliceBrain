// Model Transformer decoder-only, digeneralisasi jadi N blok ditumpuk --
// diadaptasi dari struktur 1-blok di NeuralNetLearning/10_multihead_layernorm/mha.cpp
// (dan diverifikasi ulang di engine/train_1block_regression.cpp). Perilaku
// matematis TIAP blok TIDAK BERUBAH dari mha.cpp -- cuma sekarang ada
// std::vector<TransformerBlock> yang di-loop, bukan 1 blok hardcoded.

#pragma once

#include "tensor.hpp"
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <filesystem>
#include <algorithm>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <iterator>

// CATATAN: dulu di sini ada opsi `-DALICEBRAIN_GPU` yang mengalihkan matmul
// W_out ke shim CUDA lama (engine_gpu/matmul_gpu_wout.hpp). Sudah DIHAPUS --
// jalur GPU sekarang engine penuh (engine_gpu/gpu_transformer.cuh) yang tidak
// lewat sini, dan setelah weight tying `W_out` sudah tidak ada. File shim
// lamanya dibiarkan di engine_gpu/ sebagai arsip, tidak dipakai.

struct TransformerBlock {
    std::vector<TensorPtr> W_q, W_k, W_v;  // satu per attention head
    TensorPtr W_o;
    TensorPtr ln1_gamma, ln1_beta;  // sebelum attention (Pre-LN)
    TensorPtr ln2_gamma, ln2_beta;  // sebelum feedforward (Pre-LN)
    TensorPtr W_ff1, b_ff1, W_ff2, b_ff2;
};

// WEIGHT TYING: `W_out` TIDAK ADA lagi sebagai parameter terpisah. Proyeksi
// keluaran memakai transpos `emb_karakter` (bentuknya memang pas: embedding
// [vocab x d_model], proyeksi butuh [d_model x vocab]). Praktik standar sejak
// GPT-2 (Press & Wolf 2017) -- menghapus 512.000 parameter (46% model) DAN
// biasanya menaikkan kualitas, karena "arti" sebuah token jadi satu representasi
// yang dipakai di sisi masuk maupun keluar, bukan dua yang dipelajari terpisah.
// Konsekuensi: `emb_karakter` menerima gradien dari DUA jalur (lookup embedding
// + proyeksi keluaran), ditangani otomatis oleh autodiff lewat transpos().
// PENANDA ARSITEKTUR (A2, 27 Des 2026): RMSNorm disimpan sebagai BIT TANDA (bit 31) cfg.n_head di HEADER checkpoint saja. Di
// memori cfg.n_head selalu bersih; penandanya hidup di ModelTransformer::rms. Format lama (bit mati) = LayerNorm, tak berubah
// sama sekali. Exe/skrip lama yang membaca berkas RMS melihat n_head NEGATIF -> nol head, ukuran berkas tak cocok -> DITOLAK
// cepat (bukan salah baca diam-diam).
constexpr int PENANDA_RMS = static_cast<int>(0x80000000u);
// PENANDA ARSITEKTUR (A3, 30 Des 2026): FFN SwiGLU disimpan sebagai BIT TANDA cfg.d_ff di header (pola sama PENANDA_RMS). Di
// memori cfg.d_ff = lebar F per cabang (bersih); penandanya hidup di ModelTransformer::swiglu. Bentuk SwiGLU: W_ff1 [d x 2F]
// (kolom 0..F-1 gerbang, F..2F-1 naik), b_ff1 [1 x 2F], W_ff2 [F x d] -> DAFTAR tensor checkpoint tetap sama, hanya bentuknya.
// Exe/skrip lama melihat d_ff NEGATIF -> alokasi gagal / ukuran tak cocok -> DITOLAK cepat.
constexpr int PENANDA_SWIGLU = static_cast<int>(0x80000000u);
// PENANDA ARSITEKTUR (A4, 30 Des 2026): RoPE disimpan sebagai BIT TANDA cfg.seq_len di header (pola sama). Di memori cfg.seq_len
// bersih; penandanya hidup di ModelTransformer::rope. RoPE memutar Q dan K tiap head (n_rot = d_head genap terbesar, basis
// 10000, lihat rope_tensor) dan MENGGANTIKAN embedding posisi: emb_posisi tetap ADA di daftar tensor (format checkpoint sama)
// tapi diisi NOL dan tidak ikut forward -> gradiennya nol, Adam tak menggerakkannya. Exe/skrip lama melihat seq_len NEGATIF ->
// alokasi gagal / ukuran tak cocok -> DITOLAK cepat.
constexpr int PENANDA_ROPE = static_cast<int>(0x80000000u);
inline int rope_n_rot(int d_head) { return d_head & ~1; }

struct ModelTransformer {
    TensorPtr emb_karakter, emb_posisi;
    std::vector<TransformerBlock> blocks;
    TensorPtr ln_akhir_gamma, ln_akhir_beta;
    TensorPtr b_out;
    bool rms = false;   // A2: true = RMSNorm di semua norma (ln1, ln2, ln_akhir); beta disimpan tapi tak dipakai (tetap 0)
    bool swiglu = false;   // A3: true = FFN SwiGLU (lihat PENANDA_SWIGLU), false = ReLU
    bool rope = false;     // A4: true = RoPE di Q/K, emb_posisi nol & tak dipakai (lihat PENANDA_ROPE)
};

struct ModelConfig {
    int vocab_size;
    int n_layer;
    int d_model;
    int n_head;
    int d_ff;
    int seq_len;
};

// INISIALISASI BERSKALA FAN-IN -- ditambahkan 14 Sep 2026, default MATI.
//
// KENAPA ADA. Engine ini memakai skala tetap 0,1 untuk SETIAP parameter, tanpa melihat
// lebar masukannya. Diukur lawan acuan PyTorch (yang memakai batas 1/sqrt(fan_in)):
//
//     W_q/W_k/W_v  fan_in 116 : std 0,0577 lawan 0,0536  -> 1,08x   (cocok)
//     W_o          fan_in 116 : std 0,0577 lawan 0,0536  -> 1,08x   (cocok)
//     W_ff1        fan_in 116 : std 0,0577 lawan 0,0536  -> 1,08x   (cocok)
//     W_ff2        fan_in 464 : std 0,0577 lawan 0,0268  -> 2,15x   <- DUA KALI LIPAT
//
// Semua lapisan lain kebetulan cocok karena fan-in-nya memang 116. Yang meleset cuma
// W_ff2, yang menerima d_ff = 4 x d_model. Inisialisasi terlalu besar di lapisan keluaran
// FFN adalah sebab klasik aktivasi membesar dan model memfitkan data latih terlalu cepat
// -- persis gejala yang terukur di uji contrastive: engine ini mencapai akurasi latih
// 91,3% sementara validasinya datar di 41,5%, sedangkan acuan berhenti di loss 0,73.
//
// DEFAULT MATI supaya SELURUH eksperimen lama menghasilkan angka yang identik. Ia harus
// dinyalakan eksplisit, dan run yang memakainya TIDAK sebanding dengan run yang tidak.
//
// Embedding SENGAJA tidak ikut: ia diakses lewat lookup, bukan perkalian matriks, jadi
// "fan-in" tidak punya arti yang sama di sana. Mengubahnya berarti mengubah dua hal
// sekaligus.
inline bool INIT_FANIN = false;

inline TensorPtr buat_param_bobot(int m, int n, std::mt19937& rng) {
    return buat_parameter_acak(m, n, rng,
                                INIT_FANIN ? 1.0 / std::sqrt(static_cast<double>(m)) : 0.1);
}

inline TransformerBlock buat_block(const ModelConfig& cfg, std::mt19937& rng, bool swiglu = false) {
    TransformerBlock blok;
    int d_head = cfg.d_model / cfg.n_head;
    for (int h = 0; h < cfg.n_head; ++h) {
        blok.W_q.push_back(buat_param_bobot(cfg.d_model, d_head, rng));
        blok.W_k.push_back(buat_param_bobot(cfg.d_model, d_head, rng));
        blok.W_v.push_back(buat_param_bobot(cfg.d_model, d_head, rng));
    }
    blok.W_o = buat_param_bobot(cfg.d_model, cfg.d_model, rng);
    blok.ln1_gamma = buat_tensor(1, cfg.d_model, std::vector<double>(cfg.d_model, 1.0));
    blok.ln1_beta = buat_tensor(1, cfg.d_model, std::vector<double>(cfg.d_model, 0.0));
    blok.ln2_gamma = buat_tensor(1, cfg.d_model, std::vector<double>(cfg.d_model, 1.0));
    blok.ln2_beta = buat_tensor(1, cfg.d_model, std::vector<double>(cfg.d_model, 0.0));
    const int lebar1 = swiglu ? 2 * cfg.d_ff : cfg.d_ff;   // A3: SwiGLU = gerbang|naik dalam satu matriks
    blok.W_ff1 = buat_param_bobot(cfg.d_model, lebar1, rng);
    blok.b_ff1 = buat_tensor(1, lebar1, std::vector<double>(lebar1, 0.0));
    blok.W_ff2 = buat_param_bobot(cfg.d_ff, cfg.d_model, rng);
    blok.b_ff2 = buat_tensor(1, cfg.d_model, std::vector<double>(cfg.d_model, 0.0));
    return blok;
}

inline ModelTransformer buat_model(const ModelConfig& cfg, std::mt19937& rng, bool swiglu = false, bool rope = false) {
    ModelTransformer m;
    m.swiglu = swiglu;
    m.rope = rope;
    m.emb_karakter = buat_parameter_acak(cfg.vocab_size, cfg.d_model, rng);
    m.emb_posisi = buat_parameter_acak(cfg.seq_len, cfg.d_model, rng);
    // A4: tetap diacak dulu supaya aliran rng (jadi init semua bobot lain) SAMA dgn baseline, lalu dinolkan.
    if (rope) std::fill(m.emb_posisi->nilai.begin(), m.emb_posisi->nilai.end(), 0.0);
    for (int l = 0; l < cfg.n_layer; ++l) m.blocks.push_back(buat_block(cfg, rng, swiglu));
    m.ln_akhir_gamma = buat_tensor(1, cfg.d_model, std::vector<double>(cfg.d_model, 1.0));
    m.ln_akhir_beta = buat_tensor(1, cfg.d_model, std::vector<double>(cfg.d_model, 0.0));
    m.b_out = buat_tensor(1, cfg.vocab_size, std::vector<double>(cfg.vocab_size, 0.0));
    return m;
}

// CATATAN: urutan daftar ini SEKALIGUS jadi skema file checkpoint (lihat
// simpan_model/muat_model) -- `W_out` sudah dihapus dari sini karena weight
// tying, jadi checkpoint versi lama TIDAK kompatibel. muat_model() punya
// pemeriksaan ukuran file supaya ketidakcocokan ketahuan, bukan diam-diam
// memuat data yang bergeser.
inline std::vector<TensorPtr> daftar_parameter(ModelTransformer& m) {
    std::vector<TensorPtr> p = {m.emb_karakter, m.emb_posisi, m.ln_akhir_gamma,
                                 m.ln_akhir_beta, m.b_out};
    for (auto& blok : m.blocks) {
        p.push_back(blok.W_o);
        p.push_back(blok.ln1_gamma);
        p.push_back(blok.ln1_beta);
        p.push_back(blok.ln2_gamma);
        p.push_back(blok.ln2_beta);
        p.push_back(blok.W_ff1);
        p.push_back(blok.b_ff1);
        p.push_back(blok.W_ff2);
        p.push_back(blok.b_ff2);
        for (auto& w : blok.W_q) p.push_back(w);
        for (auto& w : blok.W_k) p.push_back(w);
        for (auto& w : blok.W_v) p.push_back(w);
    }
    return p;
}

// ============================================================================
// Checkpoint save/load -- pola sama kayak NeuralNetLearning/09_transformer_chat/
// chat.cpp (simpan_model/muat_model): dump biner mentah nilai tensor, urutan
// SAMA PERSIS dengan daftar_parameter() (bukan disimpan per-nama, urutan itu
// sendiri jadi "skema"-nya). Vocab BPE TIDAK ikut disimpan di sini -- itu udah
// ditangani terpisah lewat bpe::simpan_vocab/muat_vocab (data/vocab_wiki.bpe),
// checkpoint model cuma perlu ModelConfig (buat buat_model() dengan ukuran yang
// benar sebelum ditimpa muat_tensor) + nilai parameter.
// ============================================================================

inline void simpan_tensor(std::ofstream& f, const TensorPtr& t) {
    f.write(reinterpret_cast<const char*>(t->nilai.data()),
            static_cast<std::streamsize>(t->nilai.size() * sizeof(double)));
}
inline void muat_tensor(std::ifstream& f, TensorPtr& t) {
    f.read(reinterpret_cast<char*>(t->nilai.data()),
           static_cast<std::streamsize>(t->nilai.size() * sizeof(double)));
}

// TULIS ATOMIK (audit 13 Okt 2026): ke <path>.tmp lalu ganti nama. Dulu menulis langsung ke `path`, jadi
// proses yang dibunuh di tengah meninggalkan checkpoint terpotong (muat_model menolaknya berkat cek ukuran,
// tapi checkpoint SEBELUMNYA ikut hilang). std::filesystem::rename menimpa berkas lama dalam satu langkah.
inline void simpan_model(const std::string& path, const ModelConfig& cfg, ModelTransformer& m) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary);
        ModelConfig kepala = cfg;
        if (m.rms) kepala.n_head |= PENANDA_RMS;
        if (m.swiglu) kepala.d_ff |= PENANDA_SWIGLU;
        if (m.rope) kepala.seq_len |= PENANDA_ROPE;
        f.write(reinterpret_cast<const char*>(&kepala), sizeof(kepala));
        for (auto& p : daftar_parameter(m)) simpan_tensor(f, p);
        f.flush();
        if (!f) { std::cerr << "!! gagal menulis " << tmp << " -- " << path << " TIDAK diubah\n"; return; }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) std::cerr << "!! gagal mengganti nama " << tmp << " -> " << path << ": " << ec.message() << "\n";
}

// Seluruh nilai parameter berurutan (urutan daftar_parameter) -- untuk disimpan DI DALAM file state trainer,
// supaya bobot dan state optimizer selalu berasal dari titik yang sama (audit 13 Okt 2026).
inline std::vector<double> ambil_bobot(ModelTransformer& m) {
    std::vector<double> out;
    for (auto& p : daftar_parameter(m)) out.insert(out.end(), p->nilai.begin(), p->nilai.end());
    return out;
}
// Kebalikan ambil_bobot. false (model tak diubah) bila jumlahnya tak cocok dengan arsitektur model.
inline bool pasang_bobot(ModelTransformer& m, const std::vector<double>& w) {
    size_t total = 0;
    for (auto& p : daftar_parameter(m)) total += p->nilai.size();
    if (total != w.size()) return false;
    size_t i = 0;
    for (auto& p : daftar_parameter(m)) {
        std::copy(w.begin() + i, w.begin() + i + p->nilai.size(), p->nilai.begin());
        i += p->nilai.size();
    }
    return true;
}

// ============================================================================
// Q2 (25 Des 2026): checkpoint TERKUANTISASI "ALQUANT1" (ditulis kuantisasi_simpan.py). Didekuantisasi ke double saat muat
// dgn rumus & urutan operasi SAMA dgn kuantisasi_simulasi.py -> nilai identik bit dgn model simulasi Q1 (yang angka set
// kontrolnya sudah diukur). Format: lihat docstring kuantisasi_simpan.py.
inline double alq_f16(uint16_t h) {             // IEEE half -> double, eksak
    const int e = (h >> 10) & 31, mnt = h & 1023;
    const double tanda = (h & 0x8000) ? -1.0 : 1.0;
    if (e == 0) return tanda * std::ldexp(static_cast<double>(mnt), -24);
    if (e == 31) return mnt ? std::nan("") : tanda * INFINITY;
    return tanda * std::ldexp(static_cast<double>(mnt | 1024), e - 25);
}
struct AlqBaca {
    const std::vector<unsigned char>& b; size_t i = 0; bool ok = true;
    template <typename T> T ambil() { T v{}; if (i + sizeof(T) > b.size()) { ok = false; return v; }
                                      std::memcpy(&v, b.data() + i, sizeof(T)); i += sizeof(T); return v; }
};
// Satu sub-tensor kode 1/2; tulis(baris_keluaran, kolom_masukan, nilai) menaruh nilai di tensor tujuan.
template <typename F>
inline bool alq_sub(AlqBaca& r, F tulis) {
    const int kode = r.ambil<uint8_t>(), k = r.ambil<uint8_t>(); r.ambil<uint8_t>();   // sumbu: ditangani pemanggil
    const uint32_t g0 = r.ambil<uint32_t>(), n_out = r.ambil<uint32_t>(), n_in = r.ambil<uint32_t>();
    if (!r.ok || (kode != 1 && kode != 2) || k < 1 || k > 8) return false;
    const uint32_t g = g0 ? g0 : n_in, ng = (n_in + g - 1) / g;
    std::vector<double> s((size_t)n_out * ng), lo;
    for (auto& v : s) v = alq_f16(r.ambil<uint16_t>());
    if (kode == 2) { lo.resize(s.size()); for (auto& v : lo) v = alq_f16(r.ambil<uint16_t>()); }
    const size_t n = (size_t)n_out * n_in, nb = (n * k + 7) / 8;
    if (!r.ok || r.i + nb > r.b.size()) return false;
    const unsigned char* bit = r.b.data() + r.i; r.i += nb;
    const long long qm = (1LL << (k - 1)) - 1;
    for (size_t e = 0; e < n; ++e) {
        long long q = 0;
        for (int t = 0; t < k; ++t) { const size_t p = e * k + t; q |= (long long)((bit[p >> 3] >> (p & 7)) & 1) << t; }
        const uint32_t o = (uint32_t)(e / n_in), c = (uint32_t)(e % n_in), kel = c / g;
        const double sk = s[(size_t)o * ng + kel];
        tulis(o, c, kode == 1 ? static_cast<double>(q - qm) * sk : lo[(size_t)o * ng + kel] + static_cast<double>(q) * sk);
    }
    return true;
}
inline bool muat_model_alq(const std::string& path, ModelConfig& cfg, ModelTransformer& m, std::mt19937& rng) {
    std::ifstream f(path, std::ios::binary);
    std::vector<unsigned char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    AlqBaca r{b}; r.i = 8;
    cfg = r.ambil<ModelConfig>();
    if (!r.ok) return false;
    const bool rms = (cfg.n_head & PENANDA_RMS) != 0;
    cfg.n_head &= ~PENANDA_RMS;
    const bool swiglu = (cfg.d_ff & PENANDA_SWIGLU) != 0;
    cfg.d_ff &= ~PENANDA_SWIGLU;
    const bool rope = (cfg.seq_len & PENANDA_ROPE) != 0;
    cfg.seq_len &= ~PENANDA_ROPE;
    m = buat_model(cfg, rng, swiglu, rope);
    m.rms = rms;
    for (auto& p : daftar_parameter(m)) {
        const int R = p->rows, C = p->cols;
        auto& w = p->nilai;
        const int kode = r.b.size() > r.i ? r.b[r.i] : -1;
        if (kode == 0) {
            r.i += 1;
            for (auto& v : w) v = alq_f16(r.ambil<uint16_t>());
        } else if (kode == 1 || kode == 2) {
            const int sumbu = r.b[r.i + 2];   // 0: W (masuk x keluar) disimpan transpos; 1: baris = kanal
            if (!alq_sub(r, [&](uint32_t o, uint32_t c, double v) {
                    if (sumbu == 0) w[(size_t)c * C + o] = v; else w[(size_t)o * C + c] = v; })) return false;
        } else if (kode == 3) {           // emb pecah per frekuensi: bitmap baris atas, lalu sub atas & sub sisa (sumbu 1)
            r.i += 1;
            const uint32_t n = r.ambil<uint32_t>();
            if (!r.ok || (int)n != R || r.i + (n + 7) / 8 > r.b.size()) return false;
            std::vector<int> atas, sisa;
            for (uint32_t i = 0; i < n; ++i) ((r.b[r.i + (i >> 3)] >> (i & 7)) & 1 ? atas : sisa).push_back((int)i);
            r.i += (n + 7) / 8;
            for (auto* daftar : {&atas, &sisa})
                if (!alq_sub(r, [&](uint32_t o, uint32_t c, double v) { w[(size_t)(*daftar)[o] * C + c] = v; })) return false;
        } else {
            std::cerr << "ALQ " << path << ": kode tensor tak dikenal " << kode << "\n"; return false;
        }
        if (!r.ok) break;
    }
    if (!r.ok || r.i != b.size()) {
        std::cerr << "ALQ " << path << ": berkas rusak/terpotong (posisi " << r.i << " dari " << b.size() << ")\n";
        return false;
    }
    return true;
}

inline bool muat_model(const std::string& path, ModelConfig& cfg, ModelTransformer& m, std::mt19937& rng) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    {   // Q2: berkas terkuantisasi dikenali dari magic-nya
        char magic[8] = {};
        f.read(magic, 8);
        if (f.gcount() == 8 && std::memcmp(magic, "ALQUANT1", 8) == 0) return muat_model_alq(path, cfg, m, rng);
        f.clear(); f.seekg(0, std::ios::beg);
    }
    f.read(reinterpret_cast<char*>(&cfg), sizeof(cfg));
    const bool rms = (cfg.n_head & PENANDA_RMS) != 0;   // A2: penanda RMSNorm di header (lihat PENANDA_RMS)
    cfg.n_head &= ~PENANDA_RMS;
    const bool swiglu = (cfg.d_ff & PENANDA_SWIGLU) != 0;   // A3: penanda SwiGLU (lihat PENANDA_SWIGLU)
    cfg.d_ff &= ~PENANDA_SWIGLU;
    const bool rope = (cfg.seq_len & PENANDA_ROPE) != 0;   // A4: penanda RoPE (lihat PENANDA_ROPE)
    cfg.seq_len &= ~PENANDA_ROPE;
    m = buat_model(cfg, rng, swiglu, rope);  // alokasi ukuran benar, isinya nanti ditimpa muat_tensor
    m.rms = rms;

    // Pemeriksaan ukuran file. Skema checkpoint itu cuma "cfg lalu nilai
    // parameter berurutan" -- tanpa cek ini, file dengan jumlah parameter
    // BERBEDA (mis. checkpoint sebelum weight tying, yang masih punya W_out)
    // akan dibaca bergeser dan menghasilkan model rusak TANPA error apa pun.
    long long diharapkan = static_cast<long long>(sizeof(ModelConfig));
    for (auto& p : daftar_parameter(m))
        diharapkan += static_cast<long long>(p->nilai.size() * sizeof(double));
    f.seekg(0, std::ios::end);
    long long sebenarnya = static_cast<long long>(f.tellg());
    if (sebenarnya != diharapkan) {
        std::cerr << "Checkpoint " << path << " ukurannya " << sebenarnya
                   << " byte, diharapkan " << diharapkan << " byte.\n"
                   << "Kemungkinan besar ini checkpoint format LAMA (sebelum weight tying, "
                   << "masih menyimpan W_out terpisah) -- perlu training ulang.\n";
        return false;
    }
    f.seekg(sizeof(ModelConfig), std::ios::beg);

    for (auto& p : daftar_parameter(m)) muat_tensor(f, p);
    return true;
}

inline TensorPtr multi_head_attention(const TensorPtr& X, TransformerBlock& blok,
                                       int d_head, const TensorPtr& mask, bool rope = false) {
    int panjang = X->rows;
    double skala = 1.0 / std::sqrt(static_cast<double>(d_head));
    std::vector<TensorPtr> head_outputs;
    for (size_t h = 0; h < blok.W_q.size(); ++h) {
        auto Q = matmul(X, blok.W_q[h]);
        auto K = matmul(X, blok.W_k[h]);
        if (rope) { Q = rope_tensor(Q, rope_n_rot(d_head)); K = rope_tensor(K, rope_n_rot(d_head)); }   // A4
        auto V = matmul(X, blok.W_v[h]);
        auto skor = kali_skalar(matmul(Q, transpos(K)), skala);
        TensorPtr skor_masked;
        if (panjang == baris(mask)) skor_masked = tambah(skor, mask);
        else skor_masked = tambah(skor, buat_causal_mask(panjang));
        auto attn_weights = softmax_baris(skor_masked);
        head_outputs.push_back(matmul(attn_weights, V));
    }
    auto gabungan = gabung_kolom(head_outputs);
    return matmul(gabungan, blok.W_o);
}

// Loop N blok -- TIAP blok Pre-LN persis pola mha.cpp: LayerNorm SEBELUM
// sublayer, residual pakai input ASLI (bukan yang sudah dinormalisasi).
// BATANG model: seluruh jalur sampai LayerNorm akhir, TANPA proyeksi keluaran.
//
// Dipisahkan 14 Sep 2026 karena objektif CONTRASTIVE butuh representasi per token
// (untuk dirata-ratakan jadi vektor kalimat), bukan logit kosakata. Sebelumnya jalur ini
// terkubur di dalam forward_transformer dan tidak bisa dicapai dari luar.
//
// forward_transformer di bawah memanggil fungsi ini lalu menambahkan proyeksi keluaran,
// jadi TIDAK ADA kode yang terduplikasi -- satu-satunya definisi batang model ada di sini.
// Refaktor ini diverifikasi BYTE-IDENTIK: logit 2.400 nilai dengan seed tetap dibandingkan
// sebelum dan sesudah, nol selisih.
inline TensorPtr forward_batang(const std::vector<int>& input_idx, ModelTransformer& m,
                                 const TensorPtr& mask, int n_head) {
    int panjang = static_cast<int>(input_idx.size());
    int d_head = m.emb_karakter->cols / n_head;

    std::vector<TensorPtr> baris_embedding;
    baris_embedding.reserve(panjang);
    for (int t = 0; t < panjang; ++t) {
        auto tok = ambil_baris(m.emb_karakter, input_idx[t]);
        if (m.rope) { baris_embedding.push_back(tok); continue; }   // A4: posisi lewat RoPE, emb_posisi tak dipakai
        auto pos = ambil_baris(m.emb_posisi, t);
        baris_embedding.push_back(tambah(tok, pos));
    }
    TensorPtr X = gabung_baris(baris_embedding);

    for (auto& blok : m.blocks) {
        auto X_norm1 = layer_norm_baris(X, blok.ln1_gamma, blok.ln1_beta, m.rms);
        auto attn_out = multi_head_attention(X_norm1, blok, d_head, mask, m.rope);
        auto X2 = tambah(X, attn_out);

        auto X2_norm = layer_norm_baris(X2, blok.ln2_gamma, blok.ln2_beta, m.rms);
        auto ff_pre = tambah(matmul(X2_norm, blok.W_ff1), blok.b_ff1);
        auto ff_hidden = m.swiglu ? swiglu_tensor(ff_pre) : relu_tensor(ff_pre);
        auto ff_out = tambah(matmul(ff_hidden, blok.W_ff2), blok.b_ff2);
        X = tambah(X2, ff_out);
    }

    return layer_norm_baris(X, m.ln_akhir_gamma, m.ln_akhir_beta, m.rms);
}

inline TensorPtr forward_transformer(const std::vector<int>& input_idx, ModelTransformer& m,
                                      const TensorPtr& mask, int n_head) {
    auto X_norm_akhir = forward_batang(input_idx, m, mask, n_head);
    // Weight tying: proyeksi keluaran = transpos embedding masukan. transpos()
    // sudah lolos gradient check, dan backward-nya otomatis mengalirkan gradien
    // proyeksi ini balik ke `emb_karakter` (menambah kontribusi dari lookup
    // embedding di awal forward) -- persis yang diinginkan weight tying.
    return tambah(matmul(X_norm_akhir, transpos(m.emb_karakter)), m.b_out);
}
