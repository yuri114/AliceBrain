// BPE (Byte-Pair Encoding) tokenizer -- dari nol, header-only (di-#include
// langsung, bukan dikompilasi terpisah, biar build command tetap simpel
// satu-baris kayak pola 12_deep_q_network/dst).
//
// Ide dasar: mulai dari vocab per-BYTE (256 token dasar -- bukan per-karakter
// kayak Vocab di mha.cpp, byte-level ini yang dipakai GPT-2/tokenizer modern
// karena otomatis nangani UTF-8 apapun tanpa kasus khusus), lalu berulang kali
// gabungkan PASANGAN token yang paling sering muncul BERDAMPINGAN di corpus
// jadi 1 token baru, sampai vocab_size target tercapai.
//
// train_bpe() OPTIMASI (2026-08-17): versi PERTAMA (masih ada di git history
// kalau perlu dibandingkan) itu naive -- SETIAP merge scan ULANG SELURUH
// corpus buat hitung frekuensi pasangan (O(vocab_size x panjang_corpus)).
// Diukur langsung di corpus Wikipedia 5MB/vocab=8000: makan waktu 944.8
// DETIK (~16 menit). Versi INI pakai pendekatan standar (dipakai
// implementasi BPE sungguhan kayak minbpe/HF tokenizers):
//   1. Representasikan urutan token sebagai DOUBLY LINKED LIST (bukan
//      vector polos) -- splice/merge jadi O(1) per posisi, gak perlu geser
//      seluruh array.
//   2. Hitung frekuensi SEMUA pasangan SEKALI di awal (O(n)), plus index
//      "pasangan X ada di posisi mana aja" (pair_positions).
//   3. Tiap merge: cuma UPDATE incremental di posisi yang KEPENGARUH sama
//      merge itu (biasanya jauh lebih sedikit dari seluruh corpus), bukan
//      hitung ulang semuanya dari nol.
// Ini ngubah kompleksitas dari O(merges x panjang_corpus) jadi kira-kira
// O(panjang_corpus + merges x rata-rata_kemunculan_pasangan) -- jauh lebih
// cepat begitu vocab/corpus makin besar. Diverifikasi hasilnya IDENTIK sama
// versi naive (lihat tokenizer/verifikasi_optimasi.cpp) sebelum dipercaya.

#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cstdint>

namespace bpe {

using TokenId = int;

struct MergeRule {
    TokenId a, b;      // pasangan token yang digabung
    TokenId hasil;     // token id baru hasil gabungan
};

struct BPEVocab {
    std::vector<std::string> id_ke_bytes;  // index = token id -> isi byte token itu
    std::vector<MergeRule> merges;          // URUTAN penting -- dipakai ulang saat encode()
};

struct PairKey {
    TokenId a, b;
    bool operator==(const PairKey& o) const { return a == o.a && b == o.b; }
};
struct PairKeyHash {
    size_t operator()(const PairKey& p) const {
        return (static_cast<size_t>(p.a) << 32) ^ static_cast<uint32_t>(p.b);
    }
};

// ============================================================================
// Training: bangun vocab dari corpus (VERSI OPTIMASI -- linked list + incremental update)
// ============================================================================

// `pisah_baris` (29 Sep 2026): kalau true, merge yang hasilnya MENGANDUNG '\n' ditolak -- KECUALI
// hasilnya murni '\n' ("\n\n"). Alasan: tokenizer ini tanpa pra-tokenisasi, jadi BPE bebas membuat
// token seperti ".\n\nDulu, ada " (vocab_cerita punya 72 token sejenis). Di data latih, baris baru
// lalu melebur ke kata sesudahnya; tapi prompt uji bicara BERAKHIR dengan '\n' sendirian -- keadaan
// yang hampir tak pernah dilihat model, tepat di posisi paling penting. Dengan aturan ini '\n' selalu
// berdiri sendiri, di latih maupun di prompt. Bawaan false = perilaku lama persis (vocab lama bisa
// dibuat ulang identik).
// `pisah_kata` (16 Nov 2026): kalau true, merge ditolak bila token KIRI sudah mengandung spasi. Akibatnya
// spasi hanya boleh di AKHIR token (konvensi vocab ini: "buku ", "a "), dan tak ada token yang
// menyeberangi batas kata ("apa yang ", "a mer" mustahil). Alasan: probe parafrase 16 Nov menemukan
// segmentasi lintas kata membuat kata yang sama dipecah berbeda menurut tetangganya. Bawaan false = lama.
inline BPEVocab train_bpe(const std::string& corpus, int vocab_size_target, bool pisah_baris = false,
                          bool pisah_kata = false) {
    BPEVocab vocab;
    vocab.id_ke_bytes.resize(256);
    for (int i = 0; i < 256; ++i) vocab.id_ke_bytes[i] = std::string(1, static_cast<char>(i));

    if (corpus.size() < 2) return vocab;

    // --- Bangun doubly linked list dari corpus (arena-based: prev/next
    // nyimpen INDEX ke array node, bukan pointer C++ -- lebih ringan &
    // cache-friendly, dan gampang dikasih sentinel -1 buat "gak ada"). ---
    size_t n = corpus.size();
    std::vector<TokenId> token_di_node(n);
    std::vector<long long> node_prev(n), node_next(n);
    for (size_t i = 0; i < n; ++i) {
        token_di_node[i] = static_cast<unsigned char>(corpus[i]);
        node_prev[i] = static_cast<long long>(i) - 1;
        node_next[i] = (i + 1 < n) ? static_cast<long long>(i + 1) : -1;
    }
    std::vector<bool> node_hidup(n, true);

    // pair_count: frekuensi tiap pasangan SEKARANG. pair_positions: node mana
    // aja (posisi elemen PERTAMA pasangan) yang punya pasangan ini -- dipakai
    // buat langsung lompat ke posisi yang perlu diupdate, gak scan semuanya.
    std::unordered_map<PairKey, long long, PairKeyHash> pair_count;
    std::unordered_map<PairKey, std::unordered_set<long long>, PairKeyHash> pair_positions;

    auto tambah_pasangan = [&](long long pos_a) {
        long long pos_b = node_next[pos_a];
        if (pos_b == -1) return;
        PairKey key{token_di_node[pos_a], token_di_node[pos_b]};
        pair_count[key]++;
        pair_positions[key].insert(pos_a);
    };
    auto hapus_pasangan = [&](long long pos_a, TokenId token_a, TokenId token_b) {
        PairKey key{token_a, token_b};
        auto it = pair_count.find(key);
        if (it == pair_count.end()) return;
        it->second--;
        pair_positions[key].erase(pos_a);
        if (it->second <= 0) {
            pair_count.erase(it);
            pair_positions.erase(key);
        }
    };

    // Hitung SEMUA pasangan sekali di awal -- O(n), cuma dilakukan SATU KALI.
    for (size_t i = 0; i + 1 < n; ++i) tambah_pasangan(static_cast<long long>(i));

    int next_id = 256;
    while (next_id < vocab_size_target) {
        if (pair_count.empty()) break;

        // Cari pasangan paling sering -- scan pair_count (jumlah PASANGAN
        // BERBEDA yang AKTIF, biasanya jauh lebih kecil dari panjang corpus,
        // apalagi setelah beberapa merge), BUKAN scan seluruh corpus lagi.
        //
        // Tie-break EKSPLISIT (pasangan lexicographic lebih kecil menang kalau
        // frekuensi SAMA PERSIS) -- WAJIB, bukan kosmetik: tanpa ini, hasil
        // gantung ke urutan iterasi unordered_map (implementation-defined),
        // jadi training run yang beda (atau versi kode beda kayak sekarang,
        // dibandingkan ke versi naive) bisa milih pasangan SAMA-SAMA valid
        // tapi BEDA pas ada tie -- ketemu ini pas verifikasi optimasi (lihat
        // tokenizer/verifikasi_optimasi.cpp), divergen di merge #55, dicek
        // manual kedua kandidatnya freq PERSIS 1102 -- bukan bug hitung,
        // cuma ambang tie yang gak dijamin konsisten. Dengan aturan eksplisit
        // ini, hasilnya jadi deterministik: gak gantung ke hash internal.
        PairKey terbaik{-1, -1};
        long long freq_terbaik = 0;
        auto boleh = [&](const PairKey& p) {
            const std::string& a = vocab.id_ke_bytes[p.a];
            const std::string& b = vocab.id_ke_bytes[p.b];
            if (pisah_kata && a.find(' ') != std::string::npos) return false;
            if (!pisah_baris) return true;
            bool ada_nl = a.find('\n') != std::string::npos || b.find('\n') != std::string::npos;
            if (!ada_nl) return true;
            return a.find_first_not_of('\n') == std::string::npos &&
                   b.find_first_not_of('\n') == std::string::npos;   // murni baris baru
        };
        for (auto& [pasangan, jumlah] : pair_count) {
            if (!boleh(pasangan)) continue;
            if (jumlah > freq_terbaik ||
                (jumlah == freq_terbaik && (pasangan.a < terbaik.a ||
                                             (pasangan.a == terbaik.a && pasangan.b < terbaik.b)))) {
                freq_terbaik = jumlah;
                terbaik = pasangan;
            }
        }
        if (freq_terbaik <= 1) break;

        TokenId id_baru = next_id++;
        vocab.id_ke_bytes.push_back(vocab.id_ke_bytes[terbaik.a] + vocab.id_ke_bytes[terbaik.b]);
        vocab.merges.push_back({terbaik.a, terbaik.b, id_baru});

        // Cuma proses posisi yang BENERAN punya pasangan ini -- salin dulu
        // (posisi bisa berubah/ke-invalidate pas kita modifikasi di tengah loop).
        //
        // WAJIB diurutkan ASCENDING sebelum diproses -- pair_positions nyimpen
        // unordered_set, urutan iterasinya hash-order, BUKAN posisi asli. Buat
        // pasangan yang OVERLAP SAMA DIRINYA SENDIRI (contoh: run karakter
        // sama kayak "aa", "  ", "nn" -- sering muncul di teks asli), urutan
        // proses NENTUIN hasil akhir: merge kiri-ke-kanan non-overlapping
        // (kayak versi naive, lihat bpe_naive::train_bpe) itu SATU-SATUNYA
        // urutan yang benar. Tanpa sort ini, kebukti nyata di corpus
        // Wikipedia asli (merge ke-487, vocab_size=2000): hasil beda dari
        // naive, milih pasangan yang FREKUENSINYA SALAH (bukan cuma tie beda) --
        // lihat tokenizer/debug_merge487.cpp.
        std::vector<long long> posisi_terpengaruh(pair_positions[terbaik].begin(), pair_positions[terbaik].end());
        std::sort(posisi_terpengaruh.begin(), posisi_terpengaruh.end());

        for (long long pos_a : posisi_terpengaruh) {
            if (!node_hidup[pos_a]) continue;  // udah "dimakan" merge lain di batch yang sama
            long long pos_b = node_next[pos_a];
            if (pos_b == -1 || !node_hidup[pos_b]) continue;
            if (token_di_node[pos_a] != terbaik.a || token_di_node[pos_b] != terbaik.b) continue;

            long long pos_prev = node_prev[pos_a];
            long long pos_next = node_next[pos_b];

            // Hapus pasangan LAMA yang bakal gak ada lagi setelah merge ini:
            // (prev, a) dan (b, next).
            if (pos_prev != -1) hapus_pasangan(pos_prev, token_di_node[pos_prev], terbaik.a);
            if (pos_next != -1) hapus_pasangan(pos_b, terbaik.b, token_di_node[pos_next]);
            // Pasangan (a,b) itu sendiri juga harus dihapus dari index (satu
            // kemunculan abis "dipakai").
            hapus_pasangan(pos_a, terbaik.a, terbaik.b);

            // Splice: node pos_a jadi token gabungan, node pos_b "dimatikan".
            token_di_node[pos_a] = id_baru;
            node_next[pos_a] = pos_next;
            if (pos_next != -1) node_prev[pos_next] = pos_a;
            node_hidup[pos_b] = false;

            // Tambah pasangan BARU yang muncul gara-gara merge ini:
            // (prev, id_baru) dan (id_baru, next).
            if (pos_prev != -1) tambah_pasangan(pos_prev);
            tambah_pasangan(pos_a);
        }
    }

    // Bangun urutan akhir dari linked list (buat dipakai kalau perlu -- di
    // training kita cuma butuh vocab.merges buat encode() teks lain, urutan
    // hasil training corpus ini sendiri gak dipakai lagi setelah ini).
    return vocab;
}

// ============================================================================
// Encode: teks baru -> token id, pakai urutan merge yang SAMA seperti training
// (fungsi ini TIDAK BERUBAH dari versi sebelumnya -- encode teks baru yang
// pendek gak butuh optimasi linked-list, corpus training-nya yang besar)
// ============================================================================

inline std::vector<TokenId> encode(const std::string& teks, const BPEVocab& vocab) {
    std::vector<TokenId> urutan;
    urutan.reserve(teks.size());
    for (unsigned char c : teks) urutan.push_back(static_cast<TokenId>(c));

    for (const auto& rule : vocab.merges) {
        std::vector<TokenId> urutan_baru;
        urutan_baru.reserve(urutan.size());
        for (size_t i = 0; i < urutan.size();) {
            if (i + 1 < urutan.size() && urutan[i] == rule.a && urutan[i + 1] == rule.b) {
                urutan_baru.push_back(rule.hasil);
                i += 2;
            } else {
                urutan_baru.push_back(urutan[i]);
                i += 1;
            }
        }
        urutan = std::move(urutan_baru);
    }
    return urutan;
}

// ============================================================================
// Decode: token id -> teks asli (murni gabungkan byte-string tiap token)
// ============================================================================

inline std::string decode(const std::vector<TokenId>& ids, const BPEVocab& vocab) {
    std::string hasil;
    for (TokenId id : ids) hasil += vocab.id_ke_bytes[id];
    return hasil;
}

// ============================================================================
// Simpan/muat vocab ke file (biar train.cpp/generate.cpp gak perlu re-train
// tokenizer dari nol tiap kali dijalankan)
// ============================================================================

inline void simpan_vocab(const BPEVocab& vocab, const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    int n_tokens = static_cast<int>(vocab.id_ke_bytes.size());
    f.write(reinterpret_cast<const char*>(&n_tokens), sizeof(n_tokens));
    for (const auto& b : vocab.id_ke_bytes) {
        int len = static_cast<int>(b.size());
        f.write(reinterpret_cast<const char*>(&len), sizeof(len));
        f.write(b.data(), len);
    }
    int n_merges = static_cast<int>(vocab.merges.size());
    f.write(reinterpret_cast<const char*>(&n_merges), sizeof(n_merges));
    for (const auto& r : vocab.merges) {
        f.write(reinterpret_cast<const char*>(&r.a), sizeof(r.a));
        f.write(reinterpret_cast<const char*>(&r.b), sizeof(r.b));
        f.write(reinterpret_cast<const char*>(&r.hasil), sizeof(r.hasil));
    }
}

inline BPEVocab muat_vocab(const std::string& path) {
    BPEVocab vocab;
    std::ifstream f(path, std::ios::binary);
    int n_tokens;
    f.read(reinterpret_cast<char*>(&n_tokens), sizeof(n_tokens));
    vocab.id_ke_bytes.resize(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        int len;
        f.read(reinterpret_cast<char*>(&len), sizeof(len));
        vocab.id_ke_bytes[i].resize(len);
        f.read(vocab.id_ke_bytes[i].data(), len);
    }
    int n_merges;
    f.read(reinterpret_cast<char*>(&n_merges), sizeof(n_merges));
    vocab.merges.resize(n_merges);
    for (int i = 0; i < n_merges; ++i) {
        f.read(reinterpret_cast<char*>(&vocab.merges[i].a), sizeof(TokenId));
        f.read(reinterpret_cast<char*>(&vocab.merges[i].b), sizeof(TokenId));
        f.read(reinterpret_cast<char*>(&vocab.merges[i].hasil), sizeof(TokenId));
    }
    return vocab;
}

}  // namespace bpe
