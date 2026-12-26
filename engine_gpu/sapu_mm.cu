// ALAT SAPU MATMUL PAKET 4 (26 Des 2026). Hanya ukur, tidak melatih.
// 1. Jalankan beberapa langkah training sungguhan (token acak, seperti bench_langkah.cu) lalu REKAM argumen persis tiap
//    panggilan matmul satu langkah (forward + backward), lewat -DGK_MM_CATAT.
// 2. Kelompokkan per kunci tabel (m, n, K, batch, pola A/At, pola B/Bt, K bersegmen) dan putar ulang panggilan pertama tiap
//    kelompok dgn pointer & stride ASLI: pilihan produksi (heuristik) lawan semua calon konfig 1-4 x S 1-16.
// 3. Tiap calon dicek ketepatannya terhadap keluaran produksi (galat relatif maks <= 1e-4; beda wajar FP32 ~1e-6) lalu diukur.
// 4. Cetak laporan; bila diberi path, tulis tabel (format engine_gpu/gpu_mm_tabel.cuh) berisi bentuk yang calonnya menang jelas.
// Batasan yang dijaga: panjang potongan reduksi <= GK_MM_K_POTONG (alasan galat, lihat gpu_mm_f32.cuh) dan ruang parsial
// split-K <= batas MiB (supaya VRAM tidak naik; produksi kini maks ~23 MiB per aliran).
// CATATAN: dW & dX backward di produksi berjalan bersamaan di dua aliran (GK_CABANG); di sini diukur sendiri-sendiri, jadi
// putusan akhir tetap dari bench_langkah.cu dgn & tanpa -DGK_MM_TABEL. WAJIB dijalankan di charger 220 W (di 100 W klok
// memori turun 810 MHz -> split-K tampak jauh lebih mahal dari aslinya).
// Bangun (sakelar produksi + -DGK_MM_CATAT, TANPA -DGK_MM_TABEL):
//   nvcc -O2 -std=c++17 -diag-suppress 221,177,550,128 <sakelar p3> -DGK_MM_CATAT engine_gpu/sapu_mm.cu -o build_uji/p4/sapu_mm.exe
// Pakai: ./sapu_mm.exe <d_model> <d_ff> <n_layer> [batch=16] [batas_parsial_MiB=24] [keluar_tabel=-] [ulang=30] [mode=semua|identik]
//   mode identik: tabel hanya memuat calon yang keluarannya IDENTIK BIT dgn produksi (tanpa run validasi, seperti PARSIAL_F32);
//   mode semua: calon tercepat walau mengubah numerik (wajib run validasi penuh).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <map>
#include <tuple>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#include "gpu_transformer.cuh"

#if !defined(GK_MM_CATAT) || !defined(GK_MM_F32) || !defined(GK_MM_V2) || defined(GK_MM_TABEL)
#error "bangun dgn sakelar produksi + -DGK_MM_CATAT, tanpa -DGK_MM_TABEL"
#endif

using Kunci = std::tuple<int, int, int, int, int, int, int>;   // m n K batch ta tb seg

static void jalankan(const GkPanggilMM& p, int k, int S) {   // k < 0 = jalur produksi (heuristik)
    if (k < 0) gpu_mm_df64(p.a, p.sa_i, p.sa_q, p.strideA, p.b, p.sb_q, p.sb_j, p.strideB, p.c, p.strideC, p.m, p.n, p.K,
                           p.batch, p.akumulasi, p.segL, p.segA, p.segB);
    else gk_mm_f32_v2_jalan(k, p.a, p.sa_i, p.sa_q, p.strideA, p.b, p.sb_q, p.sb_j, p.strideB, p.c, p.strideC, p.m, p.n, p.K,
                            p.batch, p.akumulasi, p.segL, p.segA, p.segB, S);
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "pakai: sapu_mm.exe <d_model> <d_ff> <n_layer> [batch=16] [batas_parsial_MiB=24] [keluar_tabel=-] [ulang=30] [mode=semua|identik]\n"); return 1; }
    const int D = std::atoi(argv[1]), F = std::atoi(argv[2]), L = std::atoi(argv[3]);
    const int B = argc > 4 ? std::atoi(argv[4]) : 16;
    const double BATAS_MIB = argc > 5 ? std::atof(argv[5]) : 24.0;
    const std::string KELUAR = argc > 6 ? argv[6] : "-";
    const int R = argc > 7 ? std::atoi(argv[7]) : 30;
    const std::string MODE = argc > 8 ? argv[8] : "semua";
    if (MODE != "semua" && MODE != "identik") { std::fprintf(stderr, "mode harus semua atau identik\n"); return 1; }
    const int H = 4, T = 64, V = 8000;
    std::printf("== keadaan GPU (klok SM, klok memori, batas daya) di awal:\n"); std::fflush(stdout);
    std::system("nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks.max.mem,power.limit --format=csv,noheader");

    std::mt19937 rng(1337);
    ModelConfig cfg{V, L, D, H, F, T};
    ModelTransformer cpu = buat_model(cfg, rng);
    GpuModel m = buat_gpu_model(cfg, B);
    for (int l = 0; l < L; ++l) m.blocks.push_back(buat_gpu_block(D, H, F, T, B));
    gpu_upload_model_from_cpu(m, cpu);
    std::vector<int> in(B * T), tg(B * T);
    std::uniform_int_distribution<int> tok(0, V - 1);
    for (int i = 0; i < B * T; ++i) { in[i] = tok(rng); tg[i] = tok(rng); }
    for (int i = 0; i < 3; ++i) { gpu_forward_batch(m, in.data(), tg.data(), B); gpu_backward(m, true); }   // pemanasan (arena, ruang parsial)
    CUDA_CHECK(cudaDeviceSynchronize());
    gk_catat_aktif() = true;
    gpu_forward_batch(m, in.data(), tg.data(), B);
    gpu_backward(m, true);
    gk_catat_aktif() = false;
    CUDA_CHECK(cudaDeviceSynchronize());

    std::map<Kunci, std::pair<GkPanggilMM, int>> kel;   // kunci -> (panggilan pertama, jumlah per langkah)
    std::vector<Kunci> urut;
    for (const auto& p : gk_catatan_mm()) {
        Kunci k{p.m, p.n, p.K, p.batch, p.sa_q == 1, p.sb_j == 1, p.segL > 0};
        auto it = kel.find(k);
        if (it == kel.end()) { kel[k] = {p, 1}; urut.push_back(k); } else ++it->second.second;
    }
    std::printf("== %zu panggilan matmul per langkah, %zu bentuk unik; ulang %d, batas parsial %.1f MiB\n",
                gk_catatan_mm().size(), kel.size(), R, BATAS_MIB);

    cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    auto waktu = [&](const GkPanggilMM& p, int k, int S) {
        for (int i = 0; i < 3; ++i) jalankan(p, k, S);
        float terbaik = 1e30f;
        for (int u = 0; u < 3; ++u) {
            CUDA_CHECK(cudaEventRecord(e0, 0));
            for (int i = 0; i < R; ++i) jalankan(p, k, S);
            CUDA_CHECK(cudaEventRecord(e1, 0)); CUDA_CHECK(cudaEventSynchronize(e1));
            float t; CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1)); terbaik = std::min(terbaik, t / R);
        }
        return terbaik;
    };
    const int BK_KONFIG[5] = {8, 8, 16, 16, 16};
    struct Baris { Kunci k; int jumlah, k_prod, S_prod, k_best, S_best; float t_prod, t_best; bool identik; };
    std::vector<Baris> hasil;
    double tot_prod = 0, tot_best = 0;
    for (const auto& kc : urut) {
        const GkPanggilMM p = kel[kc].first; const int jml = kel[kc].second;
        const size_t nC = (size_t)(p.batch - 1) * p.strideC + (size_t)p.m * p.n;
        float *simpan, *ref_d;
        CUDA_CHECK(cudaMalloc(&simpan, nC * 4)); CUDA_CHECK(cudaMalloc(&ref_d, nC * 4));
        CUDA_CHECK(cudaMemcpy(simpan, p.c, nC * 4, cudaMemcpyDeviceToDevice));
        jalankan(p, -1, 0);
        CUDA_CHECK(cudaMemcpy(ref_d, p.c, nC * 4, cudaMemcpyDeviceToDevice));
        std::vector<float> ref(nC), cal(nC);
        CUDA_CHECK(cudaMemcpy(ref.data(), ref_d, nC * 4, cudaMemcpyDeviceToHost));
        double ref_maks = 0; for (float v : ref) ref_maks = std::max(ref_maks, (double)std::fabs(v));
        const int k_prod = gk_pilih_konfig(p.m, p.n, p.K, p.batch);
        const int S_prod = k_prod > 0 ? gk_mm_pilih_S(k_prod, p.m, p.n, p.K, p.batch) : 0;
        const float t_prod = waktu(p, -1, 0);
        int kb = k_prod, Sb = S_prod; float tb = t_prod; bool idb = true;      // terbaik keseluruhan
        int ki = k_prod, Si = S_prod; float ti = t_prod;                       // terbaik yang identik bit
        std::string rinci;
        const int S_min = p.K > GK_MM_K_POTONG ? std::min(16, (p.K + GK_MM_K_POTONG - 1) / GK_MM_K_POTONG) : 1;
        for (int k = 1; k <= 4; ++k) {
            float tk_best = 1e30f; int Sk_best = 0;
            for (int S = S_min; S <= 16; ++S) {
                if (S > 1 && S > p.K / 64) break;
                const int per = (((p.K + S - 1) / S) + BK_KONFIG[k] - 1) / BK_KONFIG[k] * BK_KONFIG[k];
                if (S > 1 && (long long)(S - 1) * per >= p.K) continue;                       // potongan terakhir kosong
                if (S > 1 && (double)S * p.m * p.n * p.batch * sizeof(gk_parsial_t) / 1048576.0 > BATAS_MIB) continue;
                CUDA_CHECK(cudaMemcpy(p.c, simpan, nC * 4, cudaMemcpyDeviceToDevice));
                jalankan(p, k, S);
                CUDA_CHECK(cudaMemcpy(cal.data(), p.c, nC * 4, cudaMemcpyDeviceToHost));
                double g = 0;
                for (int z = 0; z < p.batch; ++z)
                    for (size_t e = 0; e < (size_t)p.m * p.n; ++e) {
                        const size_t i = (size_t)z * p.strideC + e;
                        g = std::max(g, (double)std::fabs(cal[i] - ref[i]));
                    }
                g /= (ref_maks + 1e-30);
                if (!(g <= 1e-4)) { std::printf("   !! k%d S%d SALAH (galat relatif %.2e) -- dilewati\n", k, S, g); continue; }
                const float t = waktu(p, k, S);
                const bool id = (g == 0.0);
                if (t < tk_best) { tk_best = t; Sk_best = S; }
                if (t < tb) { tb = t; kb = k; Sb = S; idb = id; }
                if (id && t < ti) { ti = t; ki = k; Si = S; }
            }
            if (Sk_best) { char s[64]; std::snprintf(s, sizeof s, " k%d:S%d %.3f", k, Sk_best, tk_best); rinci += s; }
        }
        // Ukur ulang BERGANTIAN produksi lawan calon terbaik (3 putaran, ambil min masing2): klok GPU bisa bergeser selama
        // sapuan, jadi putusan memakai angka ulang ini, bukan angka sapuan.
        float t_prod_ul = t_prod;
        if (!(kb == k_prod && Sb == S_prod) || !(ki == k_prod && Si == S_prod)) {
            float a1 = 1e30f, a2 = 1e30f, a3 = 1e30f;
            for (int u = 0; u < 3; ++u) {
                a1 = std::min(a1, waktu(p, -1, 0));
                if (!(kb == k_prod && Sb == S_prod)) a2 = std::min(a2, waktu(p, kb, Sb));
                if (!(ki == k_prod && Si == S_prod)) a3 = std::min(a3, waktu(p, ki, Si));
            }
            t_prod_ul = a1;
            tb = (kb == k_prod && Sb == S_prod) ? a1 : a2;
            ti = (ki == k_prod && Si == S_prod) ? a1 : a3;
        }
        const float t_prod_lap = t_prod_ul;
        // Menang jelas saja yang masuk tabel: >= 3% DAN >= 0,003 ms per panggilan; selain itu tetap heuristik.
        if (!(t_prod_ul - tb >= 0.03 * t_prod_ul && t_prod_ul - tb >= 0.003f)) { kb = k_prod; Sb = S_prod; tb = t_prod_ul; idb = true; }
        if (!(t_prod_ul - ti >= 0.03 * t_prod_ul && t_prod_ul - ti >= 0.003f)) { ki = k_prod; Si = S_prod; ti = t_prod_ul; }
        const float t_semua = tb;   // utk laporan
        if (MODE == "identik") { kb = ki; Sb = Si; tb = ti; idb = true; }
        CUDA_CHECK(cudaMemcpy(p.c, simpan, nC * 4, cudaMemcpyDeviceToDevice));   // kembalikan isi asli
        CUDA_CHECK(cudaFree(simpan)); CUDA_CHECK(cudaFree(ref_d));
        auto [mm, nn, KK, bb, ta, tbp, sg] = kc;
        std::printf("%5dx%-5d K%-5d z%-3d %-2s %-2s%-4s x%-3d prod k%d:S%-2d %.3f ms | sapuan%s%s\n", mm, nn, KK, bb,
                    ta ? "A" : "At", tbp ? "B" : "Bt", sg ? " seg" : "", jml, k_prod, S_prod, t_prod_lap, rinci.c_str(),
                    (kb == k_prod && Sb == S_prod) ? "  -> tetap" : "");
        if (!(kb == k_prod && Sb == S_prod))
            std::printf("      -> PILIH k%d:S%d %.3f ms (-%.1f%%, ukur ulang bergantian)  %s\n", kb, Sb, tb, 100.0 * (t_prod_lap - tb) / t_prod_lap,
                        idb ? "IDENTIK BIT" : "UBAH NUMERIK");
        if (MODE == "semua" && !idb && !(ki == k_prod && Si == S_prod))
            std::printf("         (terbaik identik bit: k%d:S%d %.3f ms)\n", ki, Si, ti);
        if (MODE == "identik" && t_semua < tb)
            std::printf("         (terbaik bila numerik boleh berubah: %.3f ms)\n", t_semua);
        hasil.push_back({kc, jml, k_prod, S_prod, kb, Sb, t_prod_lap, tb, idb});
        tot_prod += (double)jml * t_prod_lap; tot_best += (double)jml * tb;
    }
    std::printf("== jumlah waktu matmul per langkah (berurutan, tanpa tumpang aliran): produksi %.2f ms -> tabel %.2f ms (-%.1f%%)\n",
                tot_prod, tot_best, 100.0 * (tot_prod - tot_best) / tot_prod);
    std::printf("== keadaan GPU di akhir:\n"); std::fflush(stdout);
    std::system("nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks.max.mem,power.limit --format=csv,noheader");

    if (KELUAR != "-") {
        FILE* f = std::fopen(KELUAR.c_str(), "w");
        if (!f) { std::perror(KELUAR.c_str()); return 1; }
        std::fprintf(f, "// TABEL MATMUL PAKET 4 (calon) -- DITULIS OLEH ALAT engine_gpu/sapu_mm.cu, jangan disunting tangan.\n"
                        "// Dipakai hanya bila dibangun dgn -DGK_MM_TABEL. Bentuk: d%d ff%d L%d batch %d, batas parsial %.1f MiB, mode %s.\n"
                        "// Matmul per langkah (berurutan): heuristik %.2f ms -> tabel %.2f ms.\n#pragma once\n"
                        "struct GkTabelMM { int m, n, K, batch; signed char ta, tb, seg, k, S; };\n"
                        "// ta = operand A ber-stride 1 di sumbu K (pola \"A\"), tb = operand B ber-stride 1 di sumbu N (pola \"B\"), seg = K bersegmen.\n"
                        "static const GkTabelMM GK_TABEL_MM[] = {\n", D, F, L, B, BATAS_MIB, MODE.c_str(), tot_prod, tot_best);
        int n = 0;
        for (const auto& h : hasil) {
            if (h.k_best == h.k_prod && h.S_best == h.S_prod) continue;
            auto [mm, nn, KK, bb, ta, tbp, sg] = h.k;
            std::fprintf(f, "    {%d, %d, %d, %d, %d, %d, %d, %d, %d},   // x%d/langkah, %.3f -> %.3f ms (heuristik k%d:S%d)%s\n",
                         mm, nn, KK, bb, ta, tbp, sg, h.k_best, h.S_best, h.jumlah, h.t_prod, h.t_best, h.k_prod, h.S_prod,
                         h.identik ? " identik bit" : " UBAH NUMERIK");
            ++n;
        }
        std::fprintf(f, "    {0, 0, 0, 0, 0, 0, 0, 0, 0}   // penutup\n};\n"
                        "inline bool gk_tabel_cari(int m, int n, int K, int batch, bool ta, bool tb, bool seg, int& k, int& S) {\n"
                        "    for (const auto& e : GK_TABEL_MM) {\n        if (e.m == 0) break;\n"
                        "        if (e.m == m && e.n == n && e.K == K && e.batch == batch && e.ta == ta && e.tb == tb && e.seg == seg) {\n"
                        "            k = e.k; S = e.S; return true;\n        }\n    }\n    return false;\n}\n");
        std::fclose(f);
        std::printf("== tabel ditulis: %s (%d entri)\n", KELUAR.c_str(), n);
    }
    return 0;
}
