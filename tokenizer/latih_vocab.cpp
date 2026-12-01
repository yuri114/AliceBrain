// Melatih vocab BPE dengan ukuran & sumber yang bisa ditentukan.
//
// Build : g++ -O2 -std=c++17 tokenizer/latih_vocab.cpp -o latih_vocab.exe
// Pakai : ./latih_vocab.exe <korpus> <ukuran_vocab> <keluaran.bpe> [maks_byte_latih]
//
// KENAPA ADA (bukan memakai bpe_cli.cpp)
// --------------------------------------
// `tokenizer/bpe_cli.cpp` adalah alat VERIFIKASI: korpus, ukuran vocab, dan path
// keluarannya semua dipatri di kode, dan ia juga mencetak contoh merge untuk diperiksa
// mata. Mengubahnya berarti merusak alat uji yang sudah terverifikasi.
//
// Berkas ini cuma melatih dan menyimpan, dengan semua parameter dari argumen.
//
// DIPAKAI UNTUK APA
// -----------------
// Menguji REBALANCE DISTRIBUSI PARAMETER. Di konfigurasi sekarang (vocab 8000,
// d_model 256), 71,4% parameter model ada di tabel kosakata dan cuma 27,4% di blok
// transformer -- yaitu porsi terbesar ada di bagian yang MENGHAFAL, bukan yang
// MENGGENERALISASI. Menurunkan vocab ke 4000 membebaskan ~1 juta parameter untuk
// memperbesar d_model.
//
// PERINGATAN PENGUKURAN
// ---------------------
// Vocab yang berbeda membuat PERPLEXITY TIDAK SEBANDING: model vocab 4000 menebak dari
// 4.000 pilihan (tugas per token lebih mudah) tapi butuh lebih banyak token untuk teks
// yang sama. Perbandingan yang sah memakai BIT PER BYTE, yang tidak bergantung tokenisasi.
//
// SUMBER LATIH HARUS SAMA
// -----------------------
// `data/vocab_wiki.bpe` dilatih di `data/corpus_id.txt`. Vocab baru WAJIB dilatih di
// berkas yang sama, supaya yang berbeda cuma UKURANNYA -- kalau sumbernya ikut berubah,
// dua hal berubah sekaligus dan hasilnya tidak bisa ditelusuri sebabnya.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "bpe.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Pakai: latih_vocab.exe <korpus> <ukuran_vocab> <keluaran.bpe> "
                      "[maks_byte_latih]\n";
        return 1;
    }
    const std::string KORPUS = argv[1];
    const int UKURAN = std::atoi(argv[2]);
    const std::string KELUARAN = argv[3];
    const size_t MAKS_BYTE = (argc >= 5) ? static_cast<size_t>(std::atoll(argv[4]))
                                          : static_cast<size_t>(-1);
    // Argumen ke-5 (29 Sep 2026): "pisah_baris" -> token tak boleh menggabungkan '\n' dengan teks.
    // Lihat komentar train_bpe di bpe.hpp. Tanpa argumen = perilaku lama.
    // Argumen ke-5 juga boleh "pisah_kata" (16 Nov 2026) atau "pisah_baris+kata": spasi hanya di akhir token,
    // tak ada token lintas batas kata. Lihat train_bpe di bpe.hpp.
    const std::string OPSI = (argc >= 6) ? std::string(argv[5]) : std::string();
    const bool PISAH_BARIS = OPSI == "pisah_baris" || OPSI == "pisah_baris+kata";
    const bool PISAH_KATA = OPSI == "pisah_kata" || OPSI == "pisah_baris+kata";

    std::ifstream f(KORPUS, std::ios::binary);
    if (!f) { std::cerr << "Gak ada korpus: " << KORPUS << "\n"; return 1; }
    std::ostringstream ss; ss << f.rdbuf();
    std::string teks = ss.str();
    if (teks.size() > MAKS_BYTE) teks = teks.substr(0, MAKS_BYTE);

    std::cout << "Korpus  : " << KORPUS << "\n"
               << "  " << teks.size() << " byte dipakai untuk melatih tokenizer\n"
               << "Target  : vocab_size = " << UKURAN
               << (PISAH_BARIS ? " | pisah_baris: '\\n' tak digabung dengan teks" : "")
               << (PISAH_KATA ? " | pisah_kata: spasi hanya di akhir token" : "") << "\n\n" << std::flush;

    auto t0 = std::chrono::steady_clock::now();
    bpe::BPEVocab vocab = bpe::train_bpe(teks, UKURAN, PISAH_BARIS, PISAH_KATA);
    auto t1 = std::chrono::steady_clock::now();

    std::cout << "Selesai dalam " << std::chrono::duration<double>(t1 - t0).count()
               << " detik\n"
               << "  vocab aktual : " << vocab.id_ke_bytes.size() << " token\n"
               << "  merge rules  : " << vocab.merges.size() << "\n\n";

    bpe::simpan_vocab(vocab, KELUARAN);
    std::cout << "Disimpan ke " << KELUARAN << "\n\n";

    // Rasio kompresi: dipakai belakangan untuk menghitung BIT PER BYTE, satu-satunya
    // ukuran yang sebanding antar vocab berbeda.
    auto token = bpe::encode(teks, vocab);
    double byte_per_token = static_cast<double>(teks.size()) / token.size();
    std::cout << "Rasio kompresi di korpus latih:\n"
               << "  " << teks.size() << " byte -> " << token.size() << " token\n"
               << "  " << byte_per_token << " byte/token\n\n";

    std::cout << "10 merge PERTAMA yang dipelajari:\n";
    for (int i = 0; i < std::min<int>(10, static_cast<int>(vocab.merges.size())); ++i)
        std::cout << "  \"" << vocab.id_ke_bytes[vocab.merges[i].hasil] << "\"\n";
    return 0;
}
