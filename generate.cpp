// Entry point generate teks -- muat checkpoint (checkpoints/model.bin) + vocab
// (data/vocab_wiki.bpe) hasil train.cpp, generate teks dari prompt TANPA perlu
// training ulang. Step 6 terakhir dari rencana AliceBrain (lihat README.md).
//
// Pemakaian: ./generate.exe "prompt awal" [jumlah_token]
//   jumlah_token opsional, default 80.

#include <iostream>
#include <string>
#include <random>
#include "engine/model.hpp"
#include "tokenizer/bpe.hpp"
#include "generate_util.hpp"

int main(int argc, char** argv) {
    // Argumen ke-3: path checkpoint. Dulu dipaku ke checkpoints/model.bin, sehingga
    // membandingkan dua checkpoint memaksa promosi salah satunya ke produksi dulu --
    // merepotkan waktu menguji A8, dan bikin generate GAGAL di Colab (di sana yang ada
    // model_a10.bin, tidak ada model.bin).
    //   generate [prompt] [panjang_token] [path_checkpoint]
    //   generate [prompt] [panjang_token] [path_checkpoint] [path_vocab]
    // Argumen ke-4 ditambahkan waktu menguji rebalance vocab (4000 lawan 8000):
    // checkpoint vocab 4000 tidak bisa dipasangkan dengan vocab_wiki.bpe yang dipatri
    // di sini. Default-nya TIDAK berubah, jadi semua pemakaian lama tetap jalan.
    const std::string VOCAB_PATH = (argc >= 5) ? argv[4] : "data/vocab_wiki.bpe";

    std::string prompt = (argc >= 2) ? argv[1] : "Indonesia";
    int panjang_token = (argc >= 3) ? std::atoi(argv[2]) : 80;
    const std::string CHECKPOINT_PATH = (argc >= 4) ? argv[3] : "checkpoints/model.bin";

    // Argumen 5-7 (25 Sep 2026): suhu, top_p, seed. Bawaannya = perilaku lama (suhu 1, top_p 1,
    // seed acak). Seed tetap dipakai supaya satu kombinasi pengaturan bisa diulang persis.
    //   generate [prompt] [token] [ckpt] [vocab] [suhu] [top_p] [seed]
    const double SUHU = (argc >= 6) ? std::atof(argv[5]) : 1.0;
    const double TOP_P = (argc >= 7) ? std::atof(argv[6]) : 1.0;
    std::mt19937 rng = (argc >= 8) ? std::mt19937(static_cast<unsigned>(std::stoul(argv[7])))
                                    : std::mt19937(std::random_device{}());
    if (SUHU <= 0.0 || TOP_P <= 0.0 || TOP_P > 1.0) {
        std::cerr << "suhu harus > 0 dan top_p di (0, 1]\n";
        return 1;
    }

    ModelConfig cfg{};
    ModelTransformer model;
    if (!muat_model(CHECKPOINT_PATH, cfg, model, rng)) {
        std::cerr << "Gak ada checkpoint di " << CHECKPOINT_PATH
                   << " -- jalankan train.cpp dulu buat hasilkan checkpoint.\n";
        return 1;
    }
    std::ifstream cek_vocab(VOCAB_PATH, std::ios::binary);
    if (!cek_vocab) {
        std::cerr << "Gak ada vocab di " << VOCAB_PATH << "\n";
        return 1;
    }
    bpe::BPEVocab vocab = bpe::muat_vocab(VOCAB_PATH);
    if (static_cast<int>(vocab.id_ke_bytes.size()) != cfg.vocab_size) {
        std::cerr << "Vocab (" << vocab.id_ke_bytes.size() << " token) gak cocok sama checkpoint ("
                   << cfg.vocab_size << " token) -- checkpoint ini kayaknya dilatih pakai vocab beda.\n";
        return 1;
    }

    TensorPtr mask = buat_causal_mask(cfg.seq_len);
    std::cout << "Arsitektur: n_layer=" << cfg.n_layer << ", d_model=" << cfg.d_model
              << ", n_head=" << cfg.n_head << ", d_ff=" << cfg.d_ff << ", seq_len=" << cfg.seq_len
              << ", vocab=" << cfg.vocab_size << "\n";
    // Baris ini SEBELUM baris "Prompt:" -- uji_bicara.py memotong keluaran di penanda
    // "(N token)" + baris kosong, jadi baris "Prompt:" harus tetap jadi baris kepala terakhir.
    std::cout << "Sampling: suhu=" << SUHU << ", top_p=" << TOP_P << "\n";
    std::cout << "Prompt: \"" << prompt << "\" (" << panjang_token << " token)\n\n";

    std::string hasil = generate_teks(model, vocab, mask, rng, cfg.n_head, cfg.seq_len, panjang_token,
                                      prompt, SUHU, TOP_P);
    std::cout << hasil << "\n";
    return 0;
}
