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
struct ModelTransformer {
    TensorPtr emb_karakter, emb_posisi;
    std::vector<TransformerBlock> blocks;
    TensorPtr ln_akhir_gamma, ln_akhir_beta;
    TensorPtr b_out;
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

inline TransformerBlock buat_block(const ModelConfig& cfg, std::mt19937& rng) {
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
    blok.W_ff1 = buat_param_bobot(cfg.d_model, cfg.d_ff, rng);
    blok.b_ff1 = buat_tensor(1, cfg.d_ff, std::vector<double>(cfg.d_ff, 0.0));
    blok.W_ff2 = buat_param_bobot(cfg.d_ff, cfg.d_model, rng);
    blok.b_ff2 = buat_tensor(1, cfg.d_model, std::vector<double>(cfg.d_model, 0.0));
    return blok;
}

inline ModelTransformer buat_model(const ModelConfig& cfg, std::mt19937& rng) {
    ModelTransformer m;
    m.emb_karakter = buat_parameter_acak(cfg.vocab_size, cfg.d_model, rng);
    m.emb_posisi = buat_parameter_acak(cfg.seq_len, cfg.d_model, rng);
    for (int l = 0; l < cfg.n_layer; ++l) m.blocks.push_back(buat_block(cfg, rng));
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
        f.write(reinterpret_cast<const char*>(&cfg), sizeof(cfg));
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

inline bool muat_model(const std::string& path, ModelConfig& cfg, ModelTransformer& m, std::mt19937& rng) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.read(reinterpret_cast<char*>(&cfg), sizeof(cfg));
    m = buat_model(cfg, rng);  // alokasi ukuran benar, isinya nanti ditimpa muat_tensor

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
                                       int d_head, const TensorPtr& mask) {
    int panjang = X->rows;
    double skala = 1.0 / std::sqrt(static_cast<double>(d_head));
    std::vector<TensorPtr> head_outputs;
    for (size_t h = 0; h < blok.W_q.size(); ++h) {
        auto Q = matmul(X, blok.W_q[h]);
        auto K = matmul(X, blok.W_k[h]);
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
        auto pos = ambil_baris(m.emb_posisi, t);
        baris_embedding.push_back(tambah(tok, pos));
    }
    TensorPtr X = gabung_baris(baris_embedding);

    for (auto& blok : m.blocks) {
        auto X_norm1 = layer_norm_baris(X, blok.ln1_gamma, blok.ln1_beta);
        auto attn_out = multi_head_attention(X_norm1, blok, d_head, mask);
        auto X2 = tambah(X, attn_out);

        auto X2_norm = layer_norm_baris(X2, blok.ln2_gamma, blok.ln2_beta);
        auto ff_hidden = relu_tensor(tambah(matmul(X2_norm, blok.W_ff1), blok.b_ff1));
        auto ff_out = tambah(matmul(ff_hidden, blok.W_ff2), blok.b_ff2);
        X = tambah(X2, ff_out);
    }

    return layer_norm_baris(X, m.ln_akhir_gamma, m.ln_akhir_beta);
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
