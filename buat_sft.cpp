// Menokenisasi pasangan SFT (pesan<TAB>balasan) jadi biner untuk latih_sft_gpu (30 Sep 2026).
//
// Pesan dan balasan ditokenisasi TERPISAH: encode(pesan + "\r\n") lalu encode(balasan + "\r\n").
// Itu persis bentuk saat uji bicara -- generate.exe menokenisasi prompt "pesan\r\n" sendirian,
// lalu model melanjutkan. Menokenisasi gabungan bisa membuat BPE menggabung byte melewati batas
// pesan/balasan, yang tak pernah terjadi saat pemakaian.
// "\r\n" di akhir balasan ikut dihitung loss-nya: model belajar MENGAKHIRI balasan.
//
// Format keluaran (little-endian):
//   "ALSFT001"  8 byte
//   u32 n
//   per contoh: u16 len_pesan, u16 len_total, len_total x u16 token
// Contoh dengan len_total > MAKS+1 (tak muat di jendela MAKS input + 1 target; bawaan 64) DILEWATI dan dihitung.
//
// Build : cl /std:c++17 /EHsc /O2 /openmp buat_sft.cpp /Fe:buat_sft.exe   (lewat build_msvc.ps1)
// Pakai : ./buat_sft.exe <pasangan.tsv> <vocab.bpe> <keluaran.bin> [daftar_dilewati.txt]
// Argumen ke-4 (13 Okt 2026, untuk pilih_mmi.py): nomor baris (0-based, di antara baris ber-TAB) yang DILEWATI,
// satu per baris -- supaya pemanggil yang menyelaraskan skor per baris tahu baris mana yang tak punya skor.
// Argumen ke-5 & ke-6 (17 Nov 2026, C0 fakta-di-konteks; bawaan = perilaku lama persis):
//   [maks=64]   batas jendela (contoh > maks+1 token dilewati); 128 untuk checkpoint seq_len 128.
//   [konteks]   baris TSV 3 kolom konteks<TAB>pesan<TAB>balasan -> prompt = encode(konteks+CRLF) + encode(pesan+CRLF)
//               (tiap bagian ditokenisasi TERPISAH, sama alasannya dgn pesan/balasan). Baris 2 kolom = konteks kosong.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "tokenizer/bpe.hpp"


int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "pakai: buat_sft.exe <pasangan.tsv> <vocab.bpe> <keluaran.bin>\n"; return 1; }
    const int MAKS = (argc >= 6) ? std::stoi(argv[5]) : 64;
    const bool KONTEKS = (argc >= 7) && std::string(argv[6]) == "konteks";
    auto vocab = bpe::muat_vocab(argv[2]);
    std::ifstream f(argv[1], std::ios::binary);
    if (!f) { std::cerr << "gagal buka " << argv[1] << "\n"; return 1; }
    std::vector<std::string> konteks, pesan, balasan;
    std::string baris;
    while (std::getline(f, baris)) {
        if (!baris.empty() && baris.back() == '\r') baris.pop_back();
        size_t t = baris.find('\t');
        if (t == std::string::npos) continue;
        size_t t2 = KONTEKS ? baris.find('\t', t + 1) : std::string::npos;
        if (t2 != std::string::npos) {
            konteks.push_back(baris.substr(0, t));
            pesan.push_back(baris.substr(t + 1, t2 - t - 1));
            balasan.push_back(baris.substr(t2 + 1));
        } else {
            konteks.push_back("");
            pesan.push_back(baris.substr(0, t));
            balasan.push_back(baris.substr(t + 1));
        }
    }
    const int n = static_cast<int>(pesan.size());
    std::vector<std::vector<bpe::TokenId>> tp(n), tb(n);
    #pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < n; ++i) {
        tp[i] = bpe::encode(pesan[i] + "\r\n", vocab);
        tb[i] = bpe::encode(balasan[i] + "\r\n", vocab);
        if (!konteks[i].empty()) {
            auto tk = bpe::encode(konteks[i] + "\r\n", vocab);
            tk.insert(tk.end(), tp[i].begin(), tp[i].end());
            tp[i].swap(tk);
        }
    }
    std::ofstream o(argv[3], std::ios::binary);
    o.write("ALSFT001", 8);
    uint32_t n_tulis = 0;
    o.write(reinterpret_cast<const char*>(&n_tulis), 4);   // ditimpa di akhir
    long long lewat = 0, tok_balasan = 0, tok_total = 0;
    std::ofstream daftar_lewat;
    if (argc >= 5) daftar_lewat.open(argv[4]);
    for (int i = 0; i < n; ++i) {
        size_t lt = tp[i].size() + tb[i].size();
        if (lt > MAKS + 1 || tb[i].empty()) { ++lewat; if (daftar_lewat) daftar_lewat << i << "\n"; continue; }
        uint16_t lp = static_cast<uint16_t>(tp[i].size()), l = static_cast<uint16_t>(lt);
        o.write(reinterpret_cast<const char*>(&lp), 2);
        o.write(reinterpret_cast<const char*>(&l), 2);
        for (auto v : tp[i]) { uint16_t x = static_cast<uint16_t>(v); o.write(reinterpret_cast<const char*>(&x), 2); }
        for (auto v : tb[i]) { uint16_t x = static_cast<uint16_t>(v); o.write(reinterpret_cast<const char*>(&x), 2); }
        ++n_tulis; tok_balasan += tb[i].size(); tok_total += lt;
    }
    o.seekp(8);
    o.write(reinterpret_cast<const char*>(&n_tulis), 4);
    std::cout << "pasangan dibaca : " << n << "\n"
              << "ditulis         : " << n_tulis << "\n"
              << "dilewati (>" << MAKS + 1 << " token): " << lewat << "\n"
              << "token balasan   : " << tok_balasan << " (rata " << (double)tok_balasan / n_tulis << ")\n"
              << "token total     : " << tok_total << " (rata " << (double)tok_total / n_tulis << ")\n";
    return 0;
}
