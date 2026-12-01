// CLI standalone buat latih + verifikasi BPE tokenizer -- BELUM digabung ke
// training loop model (sesuai urutan eksekusi rencana: tokenizer dulu,
// standalone, verifikasi dulu, baru dipakai di train.cpp nanti).
//
// Verifikasi wajib (dari rencana):
// 1. Round-trip decode(encode(x)) == x untuk beberapa sampel teks Indonesia.
// 2. Rasio kompresi (token vs karakter) buat buktikan BPE lebih efisien dari
//    character-level Vocab lama di mha.cpp.

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <chrono>
#include "bpe.hpp"

std::string muat_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Gagal buka file: " << path << " (jalankan dari root proyek AliceBrain?)\n";
        std::exit(1);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int main() {
    const std::string CORPUS_PATH = "../NeuralNetLearning/05_rnn_teks/data/corpus.txt";
    const int VOCAB_SIZE = 4000;

    std::cout << "Memuat corpus (reuse dari NeuralNetLearning Pelajaran 05, belum perlu Wikipedia dulu)...\n";
    std::string teks_penuh = muat_file(CORPUS_PATH);
    // Latih di potongan yang cukup gede biar merge yang dipelajari representatif,
    // tapi gak terlalu lambat untuk verifikasi awal ini (belum dioptimasi performa).
    std::string teks_latih = teks_penuh.substr(0, std::min<size_t>(teks_penuh.size(), 300000));
    std::cout << "  " << teks_latih.size() << " byte dipakai untuk latih tokenizer\n\n";

    std::cout << "Melatih BPE, target vocab_size=" << VOCAB_SIZE << "...\n";
    auto t0 = std::chrono::steady_clock::now();
    bpe::BPEVocab vocab = bpe::train_bpe(teks_latih, VOCAB_SIZE);
    auto t1 = std::chrono::steady_clock::now();
    double detik = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "  Selesai dalam " << detik << " detik, vocab actual = " << vocab.id_ke_bytes.size()
              << " token, " << vocab.merges.size() << " merge rules\n\n";

    bpe::simpan_vocab(vocab, "data/vocab.bpe");
    std::cout << "Vocab disimpan ke data/vocab.bpe\n\n";

    // Tampilkan beberapa token hasil merge biar keliatan nyata (bukan cuma statistik)
    std::cout << "Contoh 15 merge PERTAMA yang dipelajari:\n";
    for (int i = 0; i < std::min<int>(15, static_cast<int>(vocab.merges.size())); ++i) {
        std::cout << "  \"" << vocab.id_ke_bytes[vocab.merges[i].hasil] << "\"\n";
    }
    std::cout << "\nContoh 10 merge TERAKHIR (token lebih panjang/kompleks):\n";
    int n = static_cast<int>(vocab.merges.size());
    for (int i = std::max(0, n - 10); i < n; ++i) {
        std::cout << "  \"" << vocab.id_ke_bytes[vocab.merges[i].hasil] << "\"\n";
    }

    // === Verifikasi 1: round-trip ===
    std::cout << "\n=== Verifikasi round-trip (decode(encode(x)) == x) ===\n";
    std::vector<std::string> sampel_uji = {
        "Halo, ini contoh kalimat Bahasa Indonesia buat nguji tokenizer.",
        "Angka juga harus benar: 1928, 194, dan 3.5 persen.",
        "Tanda baca: koma, titik. Titik dua: begini; titik koma juga.",
        "Kata yang jarang banget dipakai: xilofon, kuadrupel, antediluvian.",
        "Kalimat kosong di bawah ini juga harus jalan.\n\n",
    };
    bool semua_lolos = true;
    for (const auto& sampel : sampel_uji) {
        auto ids = bpe::encode(sampel, vocab);
        std::string hasil_decode = bpe::decode(ids, vocab);
        bool cocok = (hasil_decode == sampel);
        semua_lolos &= cocok;
        std::cout << "  [" << (cocok ? "COCOK" : "GAGAL") << "] \"" << sampel.substr(0, 50)
                   << (sampel.size() > 50 ? "...\"" : "\"")
                   << " -> " << ids.size() << " token\n";
        if (!cocok) {
            std::cout << "    ASLI : " << sampel << "\n";
            std::cout << "    HASIL: " << hasil_decode << "\n";
        }
    }
    std::cout << (semua_lolos ? "SEMUA round-trip COCOK.\n" : "ADA yang GAGAL round-trip -- bug!\n");

    // === Verifikasi 2: rasio kompresi (BPE vs character-level) ===
    std::cout << "\n=== Rasio kompresi (di luar data training, teks validasi corpus) ===\n";
    std::string teks_validasi = teks_penuh.substr(teks_latih.size(),
                                                     std::min<size_t>(50000, teks_penuh.size() - teks_latih.size()));
    auto ids_validasi = bpe::encode(teks_validasi, vocab);
    double rasio = static_cast<double>(teks_validasi.size()) / static_cast<double>(ids_validasi.size());
    std::cout << "  " << teks_validasi.size() << " karakter -> " << ids_validasi.size() << " token BPE\n";
    std::cout << "  Rasio kompresi: " << rasio << "x (tiap token BPE mewakili rata-rata " << rasio
              << " karakter -- character-level Vocab lama itu SELALU rasio 1.0x)\n";

    return semua_lolos ? 0 : 1;
}
