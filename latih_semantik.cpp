// Training objektif CONTRASTIVE di engine C++ -- port dari prototipe `latih_semantik.py`.
//
// KENAPA ADA
// ----------
// Uji 14 Sep 2026 (HASIL_EKSPERIMEN.md 2f): yang mengikat tugas "hubungkan dua teks"
// ternyata OBJEKTIF, bukan kapasitas. Mengganti loss dari prediksi token berikutnya jadi
// contrastive menaikkan akurasi 34,0% -> 49,5% di model yang identik sampai ke jumlah
// parameternya, sementara menaikkan parameter 4x lipat memberi nol (0,4 poin, di dalam
// lantai derau 1,58 poin).
//
// Temuan itu didapat di PyTorch karena pertanyaannya ilmiah dan perlu dijawab cepat.
// Berkas ini memindahkannya ke engine C++ yang jadi jalur produksi proyek ini.
//
// CARA MEMVERIFIKASI PORT INI -- BACA SEBELUM MEMPERCAYAI ANGKANYA
// ----------------------------------------------------------------
// Port yang salah akan tetap menghasilkan angka yang "masuk akal". Yang membuktikan port
// ini benar bukan akurasi akhirnya, melainkan TRAJEKTORI loss-nya cocok dengan acuan
// PyTorch di data dan seed yang sama. Itu pelajaran dari bug `dX_last`: ia lolos 31/31
// unit test kernel DAN verifikasi gradient satu langkah ~1e-6, lalu melumpuhkan seluruh
// training tanpa satu pun galat -- yang akhirnya menangkapnya adalah perbandingan
// trajektori multi-langkah ke implementasi independen.
//
// Jalankan keduanya di subset kecil:
//     ./latih_semantik.exe --maks-blok 2000 --epoch 2
//     python latih_semantik.py --objektif kontras --maks-blok 2000 --epoch 2
// lalu bandingkan loss per epoch. Kalau menyimpang jauh, yang salah PORT-nya, bukan
// temuannya.
//
// CATATAN KECEPATAN
// -----------------
// Jalur CPU ini jauh lebih lambat daripada acuan GPU PyTorch (jam lawan menit untuk
// 200.000 blok). Itu memang diterima: perannya VERIFIKASI KEBENARAN di skala kecil,
// bukan menjalankan skala penuh. Skala penuh menunggu port GPU.
//
// Build : g++ -O2 -std=c++17 -fopenmp latih_semantik.cpp -o latih_semantik.exe
// Pakai : ./latih_semantik.exe [--maks-blok N] [--epoch N] [--d N] [--nlayer N] [--lr X]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "engine/model.hpp"
#include "engine/semantik_ops.hpp"

struct Blok {
    std::vector<int> kueri;
    std::vector<std::vector<int>> kandidat;
    int label = 0;
};

// Membaca keluaran dump_cocok.exe. Formatnya sengaja sama persis dengan yang dibaca
// muat_bin() di sisi Python, supaya kedua implementasi melihat DATA YANG SAMA -- kalau
// datanya saja sudah beda, perbandingan trajektorinya tidak berarti apa-apa.
static std::vector<Blok> muat_bin(const std::string& path, size_t maks) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "Gak ada %s\n", path.c_str()); std::exit(1); }
    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, "ALCOCOK1", 8) != 0) {
        std::fprintf(stderr, "Format salah: %s\n", path.c_str()); std::exit(1);
    }
    uint32_t n_blok = 0;
    f.read(reinterpret_cast<char*>(&n_blok), 4);

    auto baca_urut = [&]() {
        uint16_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 2);
        std::vector<int> t(n);
        for (uint16_t i = 0; i < n; ++i) {
            uint16_t v = 0;
            f.read(reinterpret_cast<char*>(&v), 2);
            t[i] = v;
        }
        return t;
    };

    std::vector<Blok> out;
    for (uint32_t i = 0; i < n_blok; ++i) {
        uint8_t nk = 0, lb = 0;
        f.read(reinterpret_cast<char*>(&nk), 1);
        f.read(reinterpret_cast<char*>(&lb), 1);
        Blok b;
        b.label = lb;
        b.kueri = baca_urut();
        for (uint8_t j = 0; j < nk; ++j) b.kandidat.push_back(baca_urut());
        if (maks == 0 || out.size() < maks) out.push_back(std::move(b));
        else break;
    }
    return out;
}

// Dua patokan NON-MODEL, dihitung SEBELUM model dilatih.
// Aturan proyek ini: angka model tanpa patokan tidak bisa ditafsirkan. Patokan
// hitung-kata lima baris kode pernah MENGALAHKAN model d512.
static void patokan(const std::vector<Blok>& data, double* acak, double* tumpang) {
    double a = 0.0;
    int benar = 0;
    for (const auto& b : data) {
        a += 1.0 / std::max<size_t>(1, b.kandidat.size());
        std::vector<int> q = b.kueri;
        std::sort(q.begin(), q.end());
        q.erase(std::unique(q.begin(), q.end()), q.end());
        int terbaik = -1, skor_terbaik = -1;
        for (size_t i = 0; i < b.kandidat.size(); ++i) {
            std::vector<int> k = b.kandidat[i];
            std::sort(k.begin(), k.end());
            k.erase(std::unique(k.begin(), k.end()), k.end());
            std::vector<int> irisan;
            std::set_intersection(q.begin(), q.end(), k.begin(), k.end(),
                                   std::back_inserter(irisan));
            if (static_cast<int>(irisan.size()) > skor_terbaik) {
                skor_terbaik = static_cast<int>(irisan.size());
                terbaik = static_cast<int>(i);
            }
        }
        if (terbaik == b.label) benar++;
    }
    *acak = 100.0 * a / data.size();
    *tumpang = 100.0 * benar / data.size();
}

// Vektor kalimat: batang -> rerata bermask -> normalisasi L2.
// Mask yang dipakai mask PADDING, bukan kausal -- lihat alasannya di semantik_ops.hpp.
static TensorPtr vektor_kalimat(const std::vector<int>& tok, ModelTransformer& m,
                                 int n_head, int T) {
    std::vector<int> pad = tok;
    int isi = static_cast<int>(std::min<size_t>(tok.size(), static_cast<size_t>(T)));
    if (isi < 1) isi = 1;
    pad.resize(T, 0);
    auto mask = buat_mask_pad(T, isi);
    auto h = forward_batang(pad, m, mask, n_head);
    return normalisasi_l2(rerata_bermask(h, isi));
}

int main(int argc, char** argv) {
    size_t maks_blok = 2000;
    // T=32 -- lihat catatan di engine_gpu/latih_semantik_gpu.cu dan latih_semantik.py
    int epoch = 2, d_model = 116, n_layer = 2, n_head = 4, T = 32;
    std::string path_train = "data/cocok_train.bin";
    double lr = 3e-4, suhu = 0.07;
    for (int i = 1; i < argc - 1; ++i) {
        std::string a = argv[i];
        if (a == "--maks-blok") maks_blok = std::stoull(argv[++i]);
        else if (a == "--epoch") epoch = std::stoi(argv[++i]);
        else if (a == "--d") d_model = std::stoi(argv[++i]);
        else if (a == "--nlayer") n_layer = std::stoi(argv[++i]);
        else if (a == "--lr") lr = std::stod(argv[++i]);
        // Path korpus latih jadi argumen untuk uji SKALA DATA. Berkas VALIDASI sengaja
        // tetap dipatri: kedua run harus dinilai di ujian yang SAMA PERSIS, kalau tidak
        // "lebih banyak data menolong" tidak bisa dibedakan dari "ujiannya kebetulan
        // lebih mudah". Membuatnya bisa diganti berarti membuka celah itu.
        else if (a == "--train") path_train = argv[++i];
    }
    for (int i = 1; i < argc; ++i) {
        // Saklar terpisah karena tidak punya nilai. INIT_FANIN mengubah inisialisasi
        // W_ff2 dari 2,15x terlalu besar jadi berskala fan-in -- lihat model.hpp.
        // Run dengan dan tanpa saklar ini TIDAK sebanding satu sama lain.
        if (std::string(argv[i]) == "--init-fanin") INIT_FANIN = true;
    }

    auto latih = muat_bin(path_train, maks_blok);
    auto val = muat_bin("data/cocok_val.bin", 0);
    double p_acak = 0, p_tumpang = 0;
    patokan(val, &p_acak, &p_tumpang);

    std::printf("Data   : %zu blok latih, %zu blok validasi\n\n", latih.size(), val.size());
    std::printf("  korpus : %s\n", path_train.c_str());
    std::printf("PATOKAN NON-MODEL (dihitung SEBELUM model dilatih)\n");
    std::printf("  acak                       : %.1f%%\n", p_acak);
    std::printf("  tumpang-tindih token       : %.1f%%\n", p_tumpang);
    std::printf("  langit-langit korpus       : BELUM DIUKUR (bukan 100%%)\n");
    std::printf("  ACUAN PyTorch objektif sama: 49,5%% (d116, 200rb blok, epoch 6)\n\n");

    std::mt19937 rng(42);
    ModelConfig cfg{8000, n_layer, d_model, n_head, 4 * d_model, T};
    auto model = buat_model(cfg, rng);
    auto param = daftar_parameter(model);
    size_t n_par = 0;
    for (auto& p : param) n_par += p->nilai.size();
    std::printf("Model  : %zu parameter, d=%d, n_layer=%d, lr=%g, epoch=%d\n\n",
                n_par, d_model, n_layer, lr, epoch);
    std::printf("  init   : %s\n\n", INIT_FANIN ? "BERSKALA FAN-IN" : "tetap 0,1 (bawaan)");

    // Satu AdamState per parameter -- itu bentuk API di tensor.hpp.
    //
    // weight_decay 0,01 diterapkan ke SEMUA parameter, termasuk bias & LayerNorm.
    // Itu MENYIMPANG dari konvensi proyek ini (yang mengecualikan keduanya) dan
    // disengaja: acuan verifikasinya torch.optim.AdamW, yang secara bawaan meluruhkan
    // semua parameter. Trajektori tidak akan cocok kalau aturannya berbeda. Sesudah
    // port terverifikasi, ini boleh dikembalikan ke konvensi proyek.
    std::vector<AdamState> adam(param.size());
    int langkah_t = 0;
    const double WD = 0.01;
    const int BATCH = 96;      // SAMA dengan acuan PyTorch -- lihat catatan di loop

    // Penilaian dibuat menerima daftar mana pun supaya bisa dipanggil di data LATIH juga.
    //
    // KENAPA: loss latih yang runtuh ke 0,044 berarti kandidat benar hampir selalu
    // diurutkan pertama DI DATA LATIH -- jadi akurasi latih harus ~99%. Kalau ternyata
    // ~40% juga, yang rusak KODE PENILAIANNYA, bukan modelnya. Tanpa pembacaan ini,
    // "overfitting" dan "eval bug" tidak bisa dibedakan, dan keduanya menghasilkan
    // gejala yang sama persis: loss turun, akurasi validasi mandek.
    auto nilai_pada = [&](const std::vector<Blok>& data, size_t maks) {
        int benar = 0, n_nilai = 0;
        for (const auto& b : data) {
            if (maks && static_cast<size_t>(n_nilai) >= maks) break;
            n_nilai++;
            auto q = vektor_kalimat(b.kueri, model, n_head, T);
            int terbaik = -1;
            double skor_terbaik = -1e30;
            for (size_t i = 0; i < b.kandidat.size(); ++i) {
                auto k = vektor_kalimat(b.kandidat[i], model, n_head, T);
                double s = 0.0;
                for (int j = 0; j < d_model; ++j) s += q->nilai[j] * k->nilai[j];
                if (s > skor_terbaik) { skor_terbaik = s; terbaik = static_cast<int>(i); }
            }
            if (terbaik == b.label) benar++;
        }
        return 100.0 * benar / std::max(1, n_nilai);
    };
    auto nilai = [&]() { return nilai_pada(val, 0); };

    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> urutan(latih.size());
    for (size_t i = 0; i < urutan.size(); ++i) urutan[i] = static_cast<int>(i);

    for (int ep = 1; ep <= epoch; ++ep) {
        std::shuffle(urutan.begin(), urutan.end(), rng);
        double total = 0.0;
        int n = 0;
        // BATCHING -- ditemukan hilang 14 Sep 2026 lewat perbandingan trajektori.
        //
        // Versi pertama port ini melangkahkan optimizer SETIAP BLOK, sementara acuan
        // PyTorch melangkah sekali per 96 blok. Di laju belajar yang sama itu berarti
        // 96x lebih banyak langkah per epoch: loss runtuh jauh lebih cepat (0,30 lawan
        // 0,93 di epoch 4) sementara akurasi mandek di ~37% -- model MENGHAFAL, bukan
        // belajar. Matematikanya benar (gradient check lolos 5/5); yang tidak ikut
        // dipindahkan adalah PROSEDUR trainingnya.
        //
        // Gradient di engine ini menumpuk dengan `+=`, jadi akumulasi cukup dengan
        // menunda nolkan_grad dan adam_step sampai satu batch penuh terkumpul. Loss
        // dibagi ukuran batch supaya besaran gradiennya setara RATA-RATA, bukan jumlah --
        // tanpa itu laju belajar efektifnya ikut terkali ukuran batch.
        nolkan_grad(param);
        int dalam_batch = 0;
        for (int idx : urutan) {
            const Blok& b = latih[idx];
            auto q = vektor_kalimat(b.kueri, model, n_head, T);
            std::vector<TensorPtr> vk;
            for (const auto& k : b.kandidat) vk.push_back(vektor_kalimat(k, model, n_head, T));
            auto mat = gabung_baris(vk);
            auto skor = kali_skalar(matmul(q, transpos(mat)), 1.0 / suhu);
            auto loss_blok = cross_entropy_baris(skor, {b.label});
            auto loss = kali_skalar(loss_blok, 1.0 / BATCH);
            backward(loss);
            total += loss_blok->nilai[0];
            n++;
            if (++dalam_batch == BATCH) {
                // KLIP NORMA GRADIENT -- ditemukan hilang 14 Sep 2026, sesudah batching
                // diperbaiki dan trajektorinya MASIH menyimpang. Polanya menunjuk tepat
                // ke sini: epoch 1-2 cocok (1,129/1,037 lawan 1,147/1,051) lalu C++
                // runtuh jauh lebih cepat (0,221 lawan 0,797 di epoch 5). Itu ciri
                // sesuatu yang MENUMPUK, bukan salah rumus -- gradient membesar seiring
                // training, dan acuan memotongnya sementara port ini tidak.
                clip_grad_norm(param, 1.0);
                ++langkah_t;
                for (size_t i = 0; i < param.size(); ++i)
                    adam_step(param[i], adam[i], lr, langkah_t, WD);
                nolkan_grad(param);
                dalam_batch = 0;
            }
            if (n % 200 == 0)
                std::printf("    ep%d %d/%zu  loss %.4f  %.0f dtk\n", ep, n, latih.size(),
                            total / n,
                            std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t0).count()),
                std::fflush(stdout);
        }
        if (dalam_batch > 0) {          // sisa batch terakhir jangan dibuang
            clip_grad_norm(param, 1.0);
            ++langkah_t;
            for (size_t i = 0; i < param.size(); ++i)
                adam_step(param[i], adam[i], lr, langkah_t, WD);
            nolkan_grad(param);
        }
        std::printf("      [diagnostik] akurasi di DATA LATIH (300 blok): %.1f%%\n",
                    nilai_pada(latih, 300));
        std::printf("  epoch %d -> loss %.4f | AKURASI VALIDASI %.1f%% | %.0f detik\n",
                    ep, total / n, nilai(),
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t0).count());
        std::fflush(stdout);
    }

    std::printf("\nRINGKAS\n");
    std::printf("  akurasi model          : %.1f%%\n", nilai());
    std::printf("  patokan acak           : %.1f%%\n", p_acak);
    std::printf("  patokan tumpang-tindih : %.1f%%\n", p_tumpang);
    return 0;
}
