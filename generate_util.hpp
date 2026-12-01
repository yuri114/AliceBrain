// Utilitas generate teks -- dipakai bareng train.cpp (contoh tiap epoch) dan
// generate.cpp (standalone, dari checkpoint). Dipisah ke sini biar gak dobel
// kode (generate_teks() tadinya cuma ada di train.cpp).
#pragma once

#include <string>
#include <fstream>
#include <sstream>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include "engine/model.hpp"
#include "tokenizer/bpe.hpp"

inline std::string muat_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Gagal buka: " << path << "\n"; std::exit(1); }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// suhu & top_p (25 Sep 2026) -- NUCLEUS SAMPLING (Holtzman dkk. 2019).
//
// Uji bicara 25 Sep: hanya 15-19% balasan generator yang WAJAR (manusia 99%). Dugaan: sampel
// diambil dari SELURUH distribusi pada suhu 1, jadi tiap langkah ada peluang kecil memilih
// token yang sangat tidak mungkin -- dan dalam balasan 15-20 token peluang kecil itu hampir
// pasti terjadi (kata karangan ~7%/kata). top_p < 1 hanya mengambil dari kata-kata paling
// mungkin yang total peluangnya >= top_p; suhu < 1 menajamkan distribusi sebelum itu.
//
// BAWAAN suhu=1, top_p=1 = perilaku LAMA PERSIS (dibagi 1,0 eksak, tanpa pemotongan), supaya
// train_gpu.cu dan pemanggil lain yang tidak memberi argumen ini tidak berubah sedikit pun.
inline std::string generate_teks(ModelTransformer& m, const bpe::BPEVocab& vocab, const TensorPtr& mask,
                                  std::mt19937& rng, int n_head, int seq_len, int panjang_token,
                                  const std::string& mulai, double suhu = 1.0, double top_p = 1.0) {
    std::vector<bpe::TokenId> buffer = bpe::encode(mulai, vocab);

    for (int langkah = 0; langkah < panjang_token; ++langkah) {
        std::vector<int> jendela(buffer.end() - std::min<int>(seq_len, static_cast<int>(buffer.size())),
                                  buffer.end());
        auto logits = forward_transformer(jendela, m, mask, n_head);
        int t = logits->rows - 1, n = logits->cols;

        double maxv = logits->nilai[t * n] / suhu;
        for (int j = 1; j < n; ++j) maxv = std::max(maxv, logits->nilai[t * n + j] / suhu);
        std::vector<double> probs(n);
        double jumlah = 0.0;
        for (int j = 0; j < n; ++j) {
            probs[j] = std::exp(logits->nilai[t * n + j] / suhu - maxv);
            jumlah += probs[j];
        }
        for (double& p : probs) p /= jumlah;

        if (top_p < 1.0) {
            // Ambil himpunan TERKECIL token teratas yang peluang kumulatifnya >= top_p,
            // nolkan sisanya. discrete_distribution menormalkan ulang sendiri.
            std::vector<int> idx(n);
            for (int j = 0; j < n; ++j) idx[j] = j;
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return probs[a] > probs[b]; });
            double kum = 0.0;
            int simpan = 0;
            while (simpan < n && kum < top_p) kum += probs[idx[simpan++]];
            for (int k = simpan; k < n; ++k) probs[idx[k]] = 0.0;
        }

        std::discrete_distribution<int> dist(probs.begin(), probs.end());
        buffer.push_back(dist(rng));
    }
    return bpe::decode(buffer, vocab);
}
