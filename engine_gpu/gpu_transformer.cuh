// Tahap 2 (Eksperimen GPU Full-Residency): orkestrasi forward+backward+adagrad
// SATU TransformerBlock + model penuh, GPU-resident -- versi tangan dari
// forward_transformer()/multi_head_attention() di engine/model.hpp, pakai
// kernel gpu_kernels.cuh. BUKAN autodiff generik (gak ada graph/backward_lokal
// closure kayak tensor.hpp) -- urutan forward/backward DITURUNKAN MANUAL dan
// TETAP (arsitektur block-nya fix), persis gaya gpu_matmul_shim.cu tapi
// diperluas ke SEMUA operasi, bukan cuma W_out.
//
// Weight TINGGAL DI DEVICE sepanjang training (dialokasi sekali, diupdate
// in-place via adagrad kernel) -- TIDAK ADA transfer host<->device di tengah
// satu chunk. Host cuma upload token/target id (int, kecil) di awal, download
// loss (scalar) di akhir.
#pragma once
#include "gpu_kernels.cuh"
#include "gpu_arena.cuh"
#include "../engine/model.hpp"
#include <vector>
#include <cmath>
#include <iostream>
#include <cstdlib>
#include <cstring>

// ============================================================================
// GpuParam -- parameter TERLATIH (val + grad + akumulasi adagrad, semua persisten).
// Buf -- buffer cache internal (val + grad, TANPA adagrad, bukan parameter).
// ============================================================================
// val_master (double) -- SUMBER KEBENARAN, diupdate AdaGrad, gak pernah
// kena rounding float berulang tiap langkah. val (float) -- SALINAN KERJA,
// di-refresh dari val_master tiap langkah, dipakai forward/backward (compute
// tetap cepat). Pola "mixed precision master weights" standar (NVIDIA,
// arXiv:1710.03740) -- awalnya cuma diterapkan ke W_out (GpuParamD), sekarang
// diperluas ke SEMUA parameter setelah kebukti lewat instrumentasi
// (test_adagrad_drift.cu) parameter TANPA master copy ikut menyimpang besar.
// akum = "v" (second moment) kalau dipakai Adam. m = momentum (first moment,
// cuma dipakai Adam, diabaikan AdaGrad) -- dialokasi selalu (murah), biar
// param_adagrad_step & param_adam_step bisa dipanggil ke GpuParam yang sama.
// Tipe simpanan gk_r (gpu_kernels.cuh): double bawaan, float dgn -DGK_SIMPAN_F32 (M1, 23 Des 2026). Dgn float, induk dan
// salinan kerja SAMA-SAMA float -> val_master menunjuk ke val (tak ada salinan kedua): 16 byte/parameter (val, grad, m, v).
struct GpuParam { gk_r* val_master = nullptr; float* val = nullptr; float* grad = nullptr; gk_r* akum = nullptr; gk_r* m = nullptr; int size = 0; };
// val/grad boleh menunjuk ke dalam buffer bersama (gabung Q/K/V, 22 Des 2026); master & state Adam tetap sendiri-sendiri.
inline GpuParam alloc_param(int size, float* val_di = nullptr, float* grad_di = nullptr) {
    GpuParam p; p.size = size;
    if (val_di) p.val = val_di; else CUDA_CHECK(gk_tetap(&p.val, sizeof(float) * size));
    if (grad_di) p.grad = grad_di; else CUDA_CHECK(gk_tetap(&p.grad, sizeof(float) * size));
#ifdef GK_SIMPAN_F32
    p.val_master = p.val;
#else
    CUDA_CHECK(gk_tetap(&p.val_master, sizeof(double) * size));
#endif
    CUDA_CHECK(gk_tetap(&p.akum, sizeof(gk_r) * size));
    CUDA_CHECK(cudaMemset(p.akum, 0, sizeof(gk_r) * size));
    CUDA_CHECK(gk_tetap(&p.m, sizeof(gk_r) * size));
    CUDA_CHECK(cudaMemset(p.m, 0, sizeof(gk_r) * size));
    return p;
}
__global__ void gk_refresh_compute_copy(const gk_r* val_master, float* val, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) val[idx] = static_cast<float>(val_master[idx]);
}
inline void param_upload(GpuParam& p, const std::vector<double>& v) {
    gk_unggah(p.val_master, v.data(), v.size());
#ifndef GK_SIMPAN_F32
    gk_refresh_compute_copy<<<gk_grid1d(p.size, 256), 256>>>(p.val_master, p.val, p.size);
#endif
}
inline void param_zero_grad(GpuParam& p) { CUDA_CHECK(cudaMemset(p.grad, 0, sizeof(float) * p.size)); }
inline void param_adagrad_step(GpuParam& p, float lr) {
    gpu_adagrad_step_master(p.val_master, p.val, p.akum, p.grad, static_cast<double>(lr), p.size);
}
inline void param_adam_step(GpuParam& p, double lr, int langkah_t, double weight_decay = 0.0) {
    gpu_adam_step_master(p.val_master, p.val, p.m, p.akum, p.grad, lr, langkah_t, p.size, weight_decay);
}

// GpuParamD -- versi DOUBLE dari GpuParam, khusus W_out (satu-satunya
// parameter yang kebukti butuh presisi ganda lewat diagnostik).
// SEMUA double, termasuk nilainya. Sempat dicoba diberi salinan compute float
// (pola mixed-precision master weights yang dipakai GpuParam) -- DIUJI & DITOLAK
// 21 Agu 2026: 1,33x lebih cepat di kernel proyeksi kosakata, tapi run produksi
// penuh memburuk 2,2% (306,7 vs 300,1), memburuk di 9 dari 9 epoch Ronde 2 dengan
// defisit MEMBESAR. Detail di RENCANA_PERBAIKAN.md.
// Dgn -DGK_SIMPAN_F32 (M1, 23 Des 2026) seluruhnya float -- sengaja membuka lagi wilayah yang 21 Agu kalah; wajib run penuh.
struct GpuParamD { gk_r* val = nullptr; gk_r* grad = nullptr; gk_r* akum = nullptr; gk_r* m = nullptr; int size = 0; };
inline GpuParamD alloc_param_d(int size) {
    GpuParamD p; p.size = size;
    CUDA_CHECK(gk_tetap(&p.val, sizeof(gk_r) * size));
    CUDA_CHECK(gk_tetap(&p.grad, sizeof(gk_r) * size));
    CUDA_CHECK(gk_tetap(&p.akum, sizeof(gk_r) * size));
    CUDA_CHECK(cudaMemset(p.akum, 0, sizeof(gk_r) * size));
    CUDA_CHECK(gk_tetap(&p.m, sizeof(gk_r) * size));
    CUDA_CHECK(cudaMemset(p.m, 0, sizeof(gk_r) * size));
    return p;
}
inline void param_upload_d(GpuParamD& p, const std::vector<double>& v) { gk_unggah(p.val, v.data(), v.size()); }
inline void param_zero_grad_d(GpuParamD& p) { CUDA_CHECK(cudaMemset(p.grad, 0, sizeof(gk_r) * p.size)); }
inline void param_adagrad_step_d(GpuParamD& p, double lr) { gpu_adagrad_step_dd(p.val, p.akum, p.grad, lr, p.size); }
inline void param_adam_step_d(GpuParamD& p, double lr, int langkah_t, double weight_decay = 0.0) { gpu_adam_step_dd(p.val, p.m, p.akum, p.grad, lr, langkah_t, p.size, weight_decay); }

struct Buf { float* val = nullptr; float* grad = nullptr; int size = 0; };
inline Buf alloc_buf(int size) {
    Buf b; b.size = size;
    CUDA_CHECK(gk_tetap(&b.val, sizeof(float) * size));
    CUDA_CHECK(gk_tetap(&b.grad, sizeof(float) * size));
    return b;
}
inline void buf_zero_grad(Buf& b) { GK_JAM("lain: buf_zero_grad"); CUDA_CHECK(cudaMemset(b.grad, 0, sizeof(float) * b.size)); }

// DBuf -- versi DOUBLE dari Buf, dipakai KHUSUS buat nilai di "jalur residual"
// (X0, X2, X_out antar block) -- lihat komentar besar di gpu_kernels.cuh
// (dekat gk_layernorm_forward_din dkk) buat alasan kenapa jalur ini butuh
// presisi lebih tinggi dari cabang internal block yang tetap float.
// Dgn -DGK_SIMPAN_F32 (M2, 23 Des 2026) jalur residual disimpan float.
struct DBuf { gk_r* val = nullptr; gk_r* grad = nullptr; int size = 0; };
inline DBuf alloc_dbuf(int size) {
    DBuf b; b.size = size;
    CUDA_CHECK(gk_tetap(&b.val, sizeof(gk_r) * size));
    CUDA_CHECK(gk_tetap(&b.grad, sizeof(gk_r) * size));
    return b;
}
inline void dbuf_zero_grad(DBuf& b) { GK_JAM("lain: dbuf_zero_grad"); CUDA_CHECK(cudaMemset(b.grad, 0, sizeof(gk_r) * b.size)); }

// ============================================================================
// GpuBlock -- satu TransformerBlock, cache SEMUA nilai antara forward yang
// dibutuhkan backward (persis daftar yang diturunin manual di komentar plan).
// ============================================================================
struct GpuBlock {
    int n_head, d_model, d_head, d_ff, panjang;
    bool swiglu = false;   // A3: FFN SwiGLU (gk_ffn_swiglu saat dibuat); d_ff = lebar F per cabang, lebar1 = 2F
    int lebar1 = 0;        // kolom keluaran W_ff1 = swiglu ? 2*d_ff : d_ff
    bool rope = false;     // A4: RoPE di Q/K (gk_rope saat dibuat); rope_cs = tabel cos/sin [panjang x P x 2] bersama
    const double* rope_cs = nullptr;
    int batch = 1;   // kapasitas urutan paralel (29 Sep 2026); buffer dialokasi batch*panjang baris
    std::vector<GpuParam> Wq, Wk, Wv;
    // GABUNG Q/K/V (22 Des 2026): val & grad ke-3H matriks proyeksi BERSEBELAHAN, urutan z = jenis*H + h (Q0..,K0..,V0..),
    // tiap matriks d_model x d_head persis seperti sebelumnya -> checkpoint & berkas state tak berubah. Buffer Q/K/V juga
    // bersebelahan dgn urutan yang sama -> proyeksi 3H head = satu matmul ber-batch.
    float *Wqkv_val = nullptr, *Wqkv_grad = nullptr, *QKV_val = nullptr, *QKV_grad = nullptr;
    // ATENSI v2 (25 Des 2026, -DGK_ATN_V2): mm_qk / attn_w / head_out ke-H head BERSEBELAHAN ([h][urutan][..]) -> matmul kecil &
    // softmax atensi semua head dlm SATU peluncuran (z = head x urutan). Buf per head = tampilan ke dalam blok ini.
    float *ATT_val = nullptr, *ATT_grad = nullptr, *AW_val = nullptr, *AW_grad = nullptr, *HO_val = nullptr, *HO_grad = nullptr;
    GpuParam Wo, ln1_g, ln1_b, ln2_g, ln2_b, Wff1, bff1, Wff2, bff2;

    Buf X_norm1;
    float *invstd1 = nullptr, *xhat1 = nullptr;
    std::vector<Buf> Q, K, V, KT, mm_qk, scores, scores_masked, attn_w, head_out;
    Buf concat, attn_out;
    DBuf X2;  // jalur residual -- double (lihat komentar DBuf)
    float *invstd2 = nullptr, *xhat2 = nullptr;
    Buf X2_norm, ff_lin1, ff_pre, ff_hidden, ff_lin2, ff_out;
    gk_r* X_out = nullptr;   // nilai output blok (jadi input blok berikutnya) -- jalur residual
    gk_r* dX_in = nullptr;   // gradien akumulasi ke INPUT blok ini -- jalur residual
    float* mask_grad_scratch = nullptr;  // sink gradien mask (gak pernah dibaca, mask gak punya parameter)
};

// `batch` (29 Sep 2026): jumlah urutan yang bisa diproses PARALEL dalam satu forward/backward.
// Buffer baris dialokasi batch*panjang; buffer atensi batch*(panjang x panjang). Bawaan 1 =
// ukuran lama persis, jadi pemanggil lama (trainer semantik, penilai) tidak berubah.
inline GpuBlock buat_gpu_block(int d_model, int n_head, int d_ff, int panjang, int batch = 1) {
    GpuBlock b;
    b.n_head = n_head; b.d_model = d_model; b.d_head = d_model / n_head; b.d_ff = d_ff; b.panjang = panjang;
    b.batch = batch;
    b.swiglu = gk_ffn_swiglu; b.lebar1 = b.swiglu ? 2 * d_ff : d_ff;
    b.rope = gk_rope;
    if (b.rope) {   // A4: satu tabel per (panjang, d_head) untuk SEMUA blok se-proses
#if defined(GK_BLOK_DOUBLE) || defined(GK_NAIF)
        std::cerr << "!! RoPE hanya didukung jalur QKV gabungan (bukan GK_BLOK_DOUBLE / GK_NAIF)\n"; std::exit(1);
#endif
        static std::vector<std::pair<long long, double*>> tabel;
        const int dh = d_model / n_head, P = rope_n_rot(dh) / 2;
        const long long kunci = (long long)panjang * 100000 + dh;
        double* cs = nullptr;
        for (auto& e : tabel) if (e.first == kunci) cs = e.second;
        if (!cs) {
            std::vector<double> h((size_t)panjang * P * 2);
            for (int t = 0; t < panjang; ++t)
                for (int i = 0; i < P; ++i) {
                    const double sud = t * rope_theta(i, rope_n_rot(dh));
                    h[((size_t)t * P + i) * 2] = std::cos(sud); h[((size_t)t * P + i) * 2 + 1] = std::sin(sud);
                }
            CUDA_CHECK(gk_tetap(&cs, sizeof(double) * h.size()));
            CUDA_CHECK(cudaMemcpy(cs, h.data(), sizeof(double) * h.size(), cudaMemcpyHostToDevice));
            tabel.push_back({kunci, cs});
        }
        b.rope_cs = cs;
    }
    const int L1 = b.lebar1;
    int d_head = b.d_head;
    const int R = batch * panjang;           // baris total
    {
        const size_t w = (size_t)d_model * d_head, q = (size_t)R * d_head, n3 = 3 * (size_t)n_head;
        CUDA_CHECK(gk_tetap(&b.Wqkv_val, sizeof(float) * w * n3)); CUDA_CHECK(gk_tetap(&b.Wqkv_grad, sizeof(float) * w * n3));
        CUDA_CHECK(gk_tetap(&b.QKV_val, sizeof(float) * q * n3));  CUDA_CHECK(gk_tetap(&b.QKV_grad, sizeof(float) * q * n3));
        auto pw = [&](int z) { return alloc_param(d_model * d_head, b.Wqkv_val + z * w, b.Wqkv_grad + z * w); };
        auto pb = [&](int z) { Buf x; x.size = R * d_head; x.val = b.QKV_val + z * q; x.grad = b.QKV_grad + z * q; return x; };
        for (int h = 0; h < n_head; ++h) {
            b.Wq.push_back(pw(h)); b.Wk.push_back(pw(n_head + h)); b.Wv.push_back(pw(2 * n_head + h));
            b.Q.push_back(pb(h));  b.K.push_back(pb(n_head + h)); b.V.push_back(pb(2 * n_head + h));
        }
    }
    b.Wo = alloc_param(d_model * d_model);
    b.ln1_g = alloc_param(d_model); b.ln1_b = alloc_param(d_model);
    b.ln2_g = alloc_param(d_model); b.ln2_b = alloc_param(d_model);
    b.Wff1 = alloc_param(d_model * L1); b.bff1 = alloc_param(L1);
    b.Wff2 = alloc_param(d_ff * d_model); b.bff2 = alloc_param(d_model);

    b.X_norm1 = alloc_buf(R * d_model);
    CUDA_CHECK(gk_tetap(&b.invstd1, sizeof(float) * R));
    CUDA_CHECK(gk_tetap(&b.xhat1, sizeof(float) * R * d_model));
#ifdef GK_ATN_V2
    {
        const size_t tt = (size_t)batch * panjang * panjang, ho = (size_t)R * d_head;
        // SATU cudaMalloc utk keenamnya: alokasi >1 MiB dibulatkan ke halaman 2 MiB -> enam alokasi terpisah boros ~4 MiB/blok.
        float* p = nullptr;
        CUDA_CHECK(gk_tetap(&p, sizeof(float) * (4 * tt + 2 * ho) * n_head));
        b.ATT_val = p; b.ATT_grad = b.ATT_val + tt * n_head; b.AW_val = b.ATT_grad + tt * n_head;
        b.AW_grad = b.AW_val + tt * n_head; b.HO_val = b.AW_grad + tt * n_head; b.HO_grad = b.HO_val + ho * n_head;
        auto tampil = [](float* v, float* g, size_t n) { Buf x; x.size = (int)n; x.val = v; x.grad = g; return x; };
        for (int h = 0; h < n_head; ++h) {   // KT/scores/scores_masked tak dipakai jalur ini -> tak dialokasikan
            b.mm_qk.push_back(tampil(b.ATT_val + h * tt, b.ATT_grad + h * tt, tt));
            b.attn_w.push_back(tampil(b.AW_val + h * tt, b.AW_grad + h * tt, tt));
            b.head_out.push_back(tampil(b.HO_val + h * ho, b.HO_grad + h * ho, ho));
        }
    }
    for (int h = 0; h < 0; ++h) {
#else
    for (int h = 0; h < n_head; ++h) {
#endif
        b.KT.push_back(alloc_buf(batch * d_head * panjang));
        b.mm_qk.push_back(alloc_buf(batch * panjang * panjang));
#ifndef GK_ATN_V2   // atensi v2: scale+mask+softmax satu kernel, buffer perantara tak diperlukan
        b.scores.push_back(alloc_buf(batch * panjang * panjang));
        b.scores_masked.push_back(alloc_buf(batch * panjang * panjang));
#endif
        b.attn_w.push_back(alloc_buf(batch * panjang * panjang));
        b.head_out.push_back(alloc_buf(R * d_head));
    }
    b.concat = alloc_buf(R * d_model);
    b.attn_out = alloc_buf(R * d_model);
    b.X2 = alloc_dbuf(R * d_model);
    CUDA_CHECK(gk_tetap(&b.invstd2, sizeof(float) * R));
    CUDA_CHECK(gk_tetap(&b.xhat2, sizeof(float) * R * d_model));
    b.X2_norm = alloc_buf(R * d_model);
#ifdef GK_FFN_V2   // FFN di tempat (gpu_ffn_v2.cuh): tiga buffer d_ff jadi satu, dua buffer d_model jadi satu
    if (b.swiglu) {   // A3: pra-aktivasi [R x 2F] (matmul -> +bias di tempat) terpisah dari keluaran SwiGLU [R x F]
        b.ff_pre = alloc_buf(R * L1); b.ff_lin1 = b.ff_pre; b.ff_hidden = alloc_buf(R * d_ff);
    } else {
        b.ff_hidden = alloc_buf(R * d_ff); b.ff_lin1 = b.ff_hidden; b.ff_pre = b.ff_hidden;
    }
    b.ff_lin2 = alloc_buf(R * d_model); b.ff_out = b.ff_lin2;
#else
    b.ff_lin1 = alloc_buf(R * L1);
    b.ff_pre = alloc_buf(R * L1);
    b.ff_hidden = alloc_buf(R * d_ff);
    b.ff_lin2 = alloc_buf(R * d_model);
    b.ff_out = alloc_buf(R * d_model);
#endif
    CUDA_CHECK(gk_tetap(&b.X_out, sizeof(gk_r) * R * d_model));
    CUDA_CHECK(gk_tetap(&b.dX_in, sizeof(gk_r) * R * d_model));
    CUDA_CHECK(gk_tetap(&b.mask_grad_scratch, sizeof(float) * panjang * panjang));
    return b;
}

// Salin nilai parameter dari TransformerBlock CPU (model.hpp) -- dipakai
// biar init GPU BYTE-SETARA (dalam presisi float) sama CPU, hindari isu
// RNG lintas-implementasi kayak yang ketemu di verifikasi MSVC dulu.
inline void upload_block_from_cpu(GpuBlock& blk, TransformerBlock& cpu) {
    // A3 (30 Des 2026): bentuk FFN blok GPU (gk_ffn_swiglu saat buat_gpu_block) WAJIB sama dgn model CPU.
    if ((size_t)blk.Wff1.size != cpu.W_ff1->nilai.size() || (size_t)blk.bff1.size != cpu.b_ff1->nilai.size()
        || (size_t)blk.Wff2.size != cpu.W_ff2->nilai.size()) {
        std::cerr << "!! bentuk FFN blok GPU (" << (blk.swiglu ? "SwiGLU" : "ReLU") << ") tak cocok dgn model CPU -- "
                  << "isi gk_ffn_swiglu = model.swiglu SEBELUM buat_gpu_block (exe ini mungkin belum mendukung SwiGLU)\n";
        std::exit(1);
    }
    for (size_t h = 0; h < blk.Wq.size(); ++h) {
        param_upload(blk.Wq[h], cpu.W_q[h]->nilai);
        param_upload(blk.Wk[h], cpu.W_k[h]->nilai);
        param_upload(blk.Wv[h], cpu.W_v[h]->nilai);
    }
    param_upload(blk.Wo, cpu.W_o->nilai);
    param_upload(blk.ln1_g, cpu.ln1_gamma->nilai); param_upload(blk.ln1_b, cpu.ln1_beta->nilai);
    param_upload(blk.ln2_g, cpu.ln2_gamma->nilai); param_upload(blk.ln2_b, cpu.ln2_beta->nilai);
    param_upload(blk.Wff1, cpu.W_ff1->nilai); param_upload(blk.bff1, cpu.b_ff1->nilai);
    param_upload(blk.Wff2, cpu.W_ff2->nilai); param_upload(blk.bff2, cpu.b_ff2->nilai);
}

// ============================================================================
// forward_block -- urutan PERSIS multi_head_attention()+FFN di model.hpp.
// ============================================================================
// `n_seq` (29 Sep 2026): jumlah urutan aktif (<= blk.batch), masing-masing `panjang` token,
// ditaruh berurutan (urutan b = baris b*panjang .. (b+1)*panjang-1). Operasi baris berjalan atas
// n_seq*panjang baris sekaligus; atensi (QK^T, masker, softmax, AV) tetap PER URUTAN -- urutan
// tidak boleh saling melihat. Bawaan n_seq = 1 = perilaku lama.
inline void forward_block(GpuBlock& blk, const gk_r* X_in, const float* mask, int n_seq = 1) {
    int panjang = blk.panjang, d_model = blk.d_model, d_head = blk.d_head, d_ff = blk.d_ff, n_head = blk.n_head;
    float scale = 1.0f / sqrtf(static_cast<float>(d_head));
    const int R = n_seq * panjang, TT = panjang * panjang;

    gpu_layernorm_forward_din(X_in, blk.ln1_g.val, blk.ln1_b.val, blk.X_norm1.val, blk.invstd1, blk.xhat1, R, d_model);

#if defined(GK_BLOK_DOUBLE) || defined(GK_NAIF)
    for (int h = 0; h < n_head; ++h) {
        gpu_matmul_forward(blk.X_norm1.val, blk.Wq[h].val, blk.Q[h].val, R, d_model, d_head);
        gpu_matmul_forward(blk.X_norm1.val, blk.Wk[h].val, blk.K[h].val, R, d_model, d_head);
        gpu_matmul_forward(blk.X_norm1.val, blk.Wv[h].val, blk.V[h].val, R, d_model, d_head);
    }
#else
    // Q_z = X_norm1 W_z untuk ke-3H proyeksi sekaligus (batch z, A dipakai bersama).
    gpu_mm_df64(blk.X_norm1.val, d_model, 1, 0, blk.Wqkv_val, d_head, 1, (long long)d_model * d_head,
                blk.QKV_val, (long long)blk.batch * panjang * d_head, R, d_head, d_model, 3 * n_head, false);   // jarak z = KAPASITAS
    // A4: putar Q & K (z = 0..2H-1) di tempat; V tak disentuh.
    if (blk.rope) gpu_rope_putar(blk.QKV_val, blk.rope_cs, (long long)blk.batch * panjang * d_head, 2 * n_head, R, panjang, d_head,
                                 rope_n_rot(d_head) / 2, +1);
#endif
    bool atn_gabung = false;
#ifdef GK_ATN_V2
    atn_gabung = (n_seq == blk.batch);   // batch penuh: jarak antar-head = n_seq urutan -> satu jarak z seragam
    if (atn_gabung) {
        const long long sTd = (long long)panjang * d_head, q = (long long)blk.batch * panjang * d_head;
        const int Z = n_head * n_seq;
        gpu_mm_df64(blk.QKV_val, d_head, 1, sTd, blk.QKV_val + n_head * q, 1, d_head, sTd,                // S = Q K^T
                    blk.ATT_val, TT, panjang, panjang, d_head, Z, false);
        gpu_atn_maju_v2(blk.ATT_val, mask, blk.AW_val, scale, n_head * R, panjang, panjang);
        gpu_mm_df64(blk.AW_val, panjang, 1, TT, blk.QKV_val + 2 * n_head * q, d_head, 1, sTd,              // head_out = attn_w V
                    blk.HO_val, sTd, panjang, d_head, panjang, Z, false);
        for (int h = 0; h < n_head; ++h) gpu_copy_into_cols(blk.head_out[h].val, blk.concat.val, R, d_head, d_model, h * d_head);
    }
#endif
    for (int h = 0; !atn_gabung && h < n_head; ++h) {
#ifdef GK_BLOK_DOUBLE
        for (int s = 0; s < n_seq; ++s) {
            const int ob = s * panjang * d_head, ot = s * TT;
            gpu_transpose_forward(blk.K[h].val + ob, blk.KT[h].val + ob, panjang, d_head);
            gpu_matmul_forward(blk.Q[h].val + ob, blk.KT[h].val + ob, blk.mm_qk[h].val + ot, panjang, d_head, panjang);
        }
#else
        // Semua urutan sekaligus (z = urutan), K dibaca langsung sebagai K^T lewat stride --
        // transpos & buffer KT tidak dipakai lagi. S = Q K^T.
        gpu_mm_df64(blk.Q[h].val, d_head, 1, (long long)panjang * d_head,
                    blk.K[h].val, 1, d_head, (long long)panjang * d_head,
                    blk.mm_qk[h].val, TT, panjang, panjang, d_head, n_seq, false);
#endif
#ifdef GK_ATN_V2
        gpu_atn_maju_v2(blk.mm_qk[h].val, mask, blk.attn_w[h].val, scale, R, panjang, panjang);
#else
        gpu_scale_forward(blk.mm_qk[h].val, scale, blk.scores[h].val, n_seq * TT);
        gpu_add_mask_batched_forward(blk.scores[h].val, mask, blk.scores_masked[h].val, R, panjang);
        gpu_softmax_forward(blk.scores_masked[h].val, blk.attn_w[h].val, R, panjang);
#endif
#ifdef GK_BLOK_DOUBLE
        for (int s = 0; s < n_seq; ++s) {
            const int ob = s * panjang * d_head, ot = s * TT;
            gpu_matmul_forward(blk.attn_w[h].val + ot, blk.V[h].val + ob, blk.head_out[h].val + ob, panjang, panjang, d_head);
        }
#else
        // head_out = attn_w V, semua urutan sekaligus.
        gpu_mm_df64(blk.attn_w[h].val, panjang, 1, TT,
                    blk.V[h].val, d_head, 1, (long long)panjang * d_head,
                    blk.head_out[h].val, (long long)panjang * d_head, panjang, d_head, panjang, n_seq, false);
#endif
        gpu_copy_into_cols(blk.head_out[h].val, blk.concat.val, R, d_head, d_model, h * d_head);
    }
    gpu_matmul_forward(blk.concat.val, blk.Wo.val, blk.attn_out.val, R, d_model, d_model);
    gpu_add_mixed_forward(X_in, blk.attn_out.val, blk.X2.val, R * d_model);

    gpu_layernorm_forward_din(blk.X2.val, blk.ln2_g.val, blk.ln2_b.val, blk.X2_norm.val, blk.invstd2, blk.xhat2, R, d_model);
    const int L1 = blk.lebar1;
    gpu_matmul_forward(blk.X2_norm.val, blk.Wff1.val, blk.ff_lin1.val, R, d_model, L1);
    gpu_add_forward(blk.ff_lin1.val, blk.bff1.val, blk.ff_pre.val, R, L1, 1);
    if (blk.swiglu) gpu_swiglu_forward(blk.ff_pre.val, blk.ff_hidden.val, R, d_ff);   // A3
    else gpu_relu_forward(blk.ff_pre.val, blk.ff_hidden.val, R * d_ff);
    gpu_matmul_forward(blk.ff_hidden.val, blk.Wff2.val, blk.ff_lin2.val, R, d_ff, d_model);
    gpu_add_forward(blk.ff_lin2.val, blk.bff2.val, blk.ff_out.val, R, d_model, 1);
    gpu_add_mixed_forward(blk.X2.val, blk.ff_out.val, blk.X_out, R * d_model);
}

// ============================================================================
// backward_block -- KEBALIKAN urutan forward_block, turunan manual (bukan
// autodiff generik). dX_in (gradien ke X_in) nampung DUA kontribusi:
// dari X2=tambah(X_in,attn_out) DAN dari X_norm1=layer_norm(X_in,...) --
// persis semantik akumulasi (+=) tensor.hpp CPU buat tensor yang dipakai
// lebih dari sekali. Parameter grad (Wq/Wk/.../bff2) DIAKUMULASI (+=),
// caller WAJIB nolkan semua parameter grad sekali per training step
// SEBELUM manggil backward_block manapun (persis nolkan_grad CPU).
// ============================================================================
inline void backward_block(GpuBlock& blk, const gk_r* X_in, const gk_r* dXout_incoming,
                            gk_r* dX_in_result, const float* mask, int n_seq = 1) {
    int panjang = blk.panjang, d_model = blk.d_model, d_head = blk.d_head, d_ff = blk.d_ff, n_head = blk.n_head;
    float scale = 1.0f / sqrtf(static_cast<float>(d_head));
    const int R = n_seq * panjang, TT = panjang * panjang;
    (void)mask;   // masker tak punya parameter; gradiennya tak ditampung (lihat gk_add_mask_batched_backward)

    gpu_zero_d(dX_in_result, R * d_model);
    dbuf_zero_grad(blk.X2); buf_zero_grad(blk.attn_out); buf_zero_grad(blk.concat);
    buf_zero_grad(blk.X_norm1); buf_zero_grad(blk.X2_norm);
#ifdef GK_FFN_V2
    buf_zero_grad(blk.ff_hidden); buf_zero_grad(blk.ff_lin2);   // ff_lin1/ff_pre & ff_out = buffer yg sama
#else
    buf_zero_grad(blk.ff_lin1); buf_zero_grad(blk.ff_pre); buf_zero_grad(blk.ff_hidden);
    buf_zero_grad(blk.ff_lin2); buf_zero_grad(blk.ff_out);
#endif
#ifdef GK_ATN_V2
    {   // blok bersebelahan -> satu memset per buffer (= menolkan tiap Buf per head)
        const size_t tt = (size_t)blk.batch * panjang * panjang, ho = (size_t)blk.batch * panjang * d_head;
        CUDA_CHECK(cudaMemset(blk.QKV_grad, 0, sizeof(float) * 3 * n_head * ho));
        CUDA_CHECK(cudaMemset(blk.ATT_grad, 0, sizeof(float) * n_head * tt));
        CUDA_CHECK(cudaMemset(blk.AW_grad, 0, sizeof(float) * n_head * tt));
        CUDA_CHECK(cudaMemset(blk.HO_grad, 0, sizeof(float) * n_head * ho));
    }
    for (int h = 0; h < 0; ++h) {
#else
    for (int h = 0; h < n_head; ++h) {
#endif
        buf_zero_grad(blk.Q[h]); buf_zero_grad(blk.K[h]); buf_zero_grad(blk.V[h]);
        buf_zero_grad(blk.KT[h]); buf_zero_grad(blk.mm_qk[h]);
#ifndef GK_ATN_V2   // v2 tak punya buffer perantara scores/scores_masked
        buf_zero_grad(blk.scores[h]); buf_zero_grad(blk.scores_masked[h]);
#endif
        buf_zero_grad(blk.attn_w[h]); buf_zero_grad(blk.head_out[h]);
    }

    // X_out = tambah(X2, ff_out) -- campuran double(X2)+float(ff_out)
    gpu_add_mixed_backward(dXout_incoming, blk.X2.grad, blk.ff_out.grad, R * d_model);
    // ff_out = tambah(ff_lin2, bff2)
#ifdef GK_FFN_V2
    gpu_ffn_bias_mundur_v2(blk.ff_out.grad, blk.bff2.grad, R, d_model);
#else
    gpu_add_backward(blk.ff_out.grad, blk.ff_lin2.grad, blk.bff2.grad, R, d_model, 1);
#endif
    // ff_lin2 = matmul(ff_hidden, Wff2)
    gpu_matmul_backward(blk.ff_hidden.val, blk.Wff2.val, blk.ff_lin2.grad, blk.ff_hidden.grad, blk.Wff2.grad, R, d_ff, d_model);
    // ff_hidden = relu(ff_pre)  |  A3: swiglu(ff_pre)
    const int L1 = blk.lebar1;
#ifdef GK_FFN_V2   // relu-mundur + bias-mundur di tempat; topeng dari ff_hidden
    if (blk.swiglu) gpu_swiglu_backward(blk.ff_hidden.grad, blk.ff_pre.val, blk.ff_pre.grad, blk.bff1.grad, R, d_ff);
    else gpu_ffn_relu_bias_mundur_v2(blk.ff_hidden.grad, blk.ff_hidden.val, blk.bff1.grad, R, d_ff);
#else
    if (blk.swiglu) gpu_swiglu_backward(blk.ff_hidden.grad, blk.ff_pre.val, blk.ff_pre.grad, nullptr, R, d_ff);
    else gpu_relu_backward(blk.ff_hidden.grad, blk.ff_pre.val, blk.ff_pre.grad, R * d_ff);
    // ff_pre = tambah(ff_lin1, bff1)
    gpu_add_backward(blk.ff_pre.grad, blk.ff_lin1.grad, blk.bff1.grad, R, L1, 1);
#endif
    // ff_lin1 = matmul(X2_norm, Wff1)
    gpu_matmul_backward(blk.X2_norm.val, blk.Wff1.val, blk.ff_lin1.grad, blk.X2_norm.grad, blk.Wff1.grad, R, d_model, L1);
    // X2_norm = layer_norm(X2, ln2) -> kontribusi ke-2 buat dX2 (akumulasi, X2 double)
    gpu_layernorm_backward_dout(blk.X2_norm.grad, blk.ln2_g.val, blk.xhat2, blk.invstd2, blk.X2.grad, blk.ln2_g.grad, blk.ln2_b.grad, R, d_model);

    // X2 = tambah(X_in, attn_out) -> dX_in_result kontribusi #1, dattn_out
    gpu_add_mixed_backward(blk.X2.grad, dX_in_result, blk.attn_out.grad, R * d_model);
    // attn_out = matmul(concat, Wo)
    gpu_matmul_backward(blk.concat.val, blk.Wo.val, blk.attn_out.grad, blk.concat.grad, blk.Wo.grad, R, d_model, d_model);

    bool atn_gabung = false;
#ifdef GK_ATN_V2
    atn_gabung = (n_seq == blk.batch);
    if (atn_gabung) {   // urutan antar-head berubah, tapi tiap head menulis buffer miliknya sendiri -> hasil sama
        const long long sTd = (long long)panjang * d_head, q = (long long)blk.batch * panjang * d_head;
        const int Z = n_head * n_seq;
        for (int h = 0; h < n_head; ++h) gpu_copy_from_cols(blk.concat.grad, blk.head_out[h].grad, R, d_head, d_model, h * d_head);
        gk_cabang_mulai();
        gpu_mm_df64(blk.AW_val, 1, panjang, TT, blk.HO_grad, d_head, 1, sTd,                               // dV += attn_w^T dHO
                    blk.QKV_grad + 2 * n_head * q, sTd, panjang, d_head, panjang, Z, true);
        gk_cabang_utama();
        gpu_mm_df64(blk.HO_grad, d_head, 1, sTd, blk.QKV_val + 2 * n_head * q, 1, d_head, sTd,            // d attn_w += dHO V^T
                    blk.AW_grad, TT, panjang, panjang, d_head, Z, true);
        gk_cabang_gabung();
        gpu_atn_mundur_v2(blk.AW_grad, blk.AW_val, blk.ATT_grad, scale, n_head * R, panjang);
        gk_cabang_mulai();
        gpu_mm_df64(blk.ATT_grad, 1, panjang, TT, blk.QKV_val, d_head, 1, sTd,                             // dK += dS^T Q
                    blk.QKV_grad + n_head * q, sTd, panjang, d_head, panjang, Z, true);
        gk_cabang_utama();
        gpu_mm_df64(blk.ATT_grad, panjang, 1, TT, blk.QKV_val + n_head * q, d_head, 1, sTd,                // dQ += dS K
                    blk.QKV_grad, sTd, panjang, d_head, panjang, Z, true);
        gk_cabang_gabung();
    }
#endif
    for (int h = 0; !atn_gabung && h < n_head; ++h) {
        gpu_copy_from_cols(blk.concat.grad, blk.head_out[h].grad, R, d_head, d_model, h * d_head);
#ifdef GK_BLOK_DOUBLE
        for (int s = 0; s < n_seq; ++s) {
            const int ob = s * panjang * d_head, ot = s * TT;
            gpu_matmul_backward(blk.attn_w[h].val + ot, blk.V[h].val + ob, blk.head_out[h].grad + ob,
                                blk.attn_w[h].grad + ot, blk.V[h].grad + ob, panjang, panjang, d_head);
        }
#else
        {
            const long long sTd = (long long)panjang * d_head;
            // d attn_w += d head_out * V^T      (B(q=p, j) = V[j*dh + p])
            gpu_mm_df64(blk.head_out[h].grad, d_head, 1, sTd, blk.V[h].val, 1, d_head, sTd,
                        blk.attn_w[h].grad, TT, panjang, panjang, d_head, n_seq, true);
            // dV += attn_w^T * d head_out        (A(j, q=i) = attn_w[i*T + j])
            gpu_mm_df64(blk.attn_w[h].val, 1, panjang, TT, blk.head_out[h].grad, d_head, 1, sTd,
                        blk.V[h].grad, sTd, panjang, d_head, panjang, n_seq, true);
        }
#endif
#ifdef GK_ATN_V2
        gpu_atn_mundur_v2(blk.attn_w[h].grad, blk.attn_w[h].val, blk.mm_qk[h].grad, scale, R, panjang);
#else
        gpu_softmax_backward(blk.attn_w[h].grad, blk.attn_w[h].val, blk.scores_masked[h].grad, R, panjang);
        gpu_add_mask_batched_backward(blk.scores_masked[h].grad, blk.scores[h].grad, n_seq * TT);
        gpu_scale_backward(blk.scores[h].grad, scale, blk.mm_qk[h].grad, n_seq * TT);
#endif
#ifdef GK_BLOK_DOUBLE
        for (int s = 0; s < n_seq; ++s) {
            const int ob = s * panjang * d_head, ot = s * TT;
            gpu_matmul_backward(blk.Q[h].val + ob, blk.KT[h].val + ob, blk.mm_qk[h].grad + ot,
                                blk.Q[h].grad + ob, blk.KT[h].grad + ob, panjang, d_head, panjang);
            gpu_transpose_backward(blk.KT[h].grad + ob, blk.K[h].grad + ob, panjang, d_head);
        }
#else
        {
            const long long sTd = (long long)panjang * d_head;
            // dQ += dS * K                        (K baris-mayor biasa)
            gpu_mm_df64(blk.mm_qk[h].grad, panjang, 1, TT, blk.K[h].val, d_head, 1, sTd,
                        blk.Q[h].grad, sTd, panjang, d_head, panjang, n_seq, true);
            // dK += dS^T * Q                      (A(j, q=i) = dS[i*T + j])
            gpu_mm_df64(blk.mm_qk[h].grad, 1, panjang, TT, blk.Q[h].val, d_head, 1, sTd,
                        blk.K[h].grad, sTd, panjang, d_head, panjang, n_seq, true);
        }
#endif
#if defined(GK_BLOK_DOUBLE) || defined(GK_NAIF)
        gpu_matmul_backward(blk.X_norm1.val, blk.Wq[h].val, blk.Q[h].grad, blk.X_norm1.grad, blk.Wq[h].grad, R, d_model, d_head);
        gpu_matmul_backward(blk.X_norm1.val, blk.Wk[h].val, blk.K[h].grad, blk.X_norm1.grad, blk.Wk[h].grad, R, d_model, d_head);
        gpu_matmul_backward(blk.X_norm1.val, blk.Wv[h].val, blk.V[h].grad, blk.X_norm1.grad, blk.Wv[h].grad, R, d_model, d_head);
#endif
    }
#if !defined(GK_BLOK_DOUBLE) && !defined(GK_NAIF)
    {
        // jarak antar-z buffer Q/K/V = KAPASITAS (blk.batch), BUKAN n_seq aktif (bug 22 Des: validasi n_seq < batch salah tulis)
        const long long w = (long long)d_model * d_head, q = (long long)blk.batch * panjang * d_head;
        // A4: dQ/dK masih terhadap Q/K TERPUTAR -> putar balik (sudut -t) jadi gradien terhadap keluaran proyeksi.
        if (blk.rope) gpu_rope_putar(blk.QKV_grad, blk.rope_cs, q, 2 * n_head, R, panjang, d_head, rope_n_rot(d_head) / 2, -1);
        // dW_z += X_norm1^T dQ_z  (batch z)
        gk_cabang_mulai();   // GK_CABANG: dWqkv di aliran 2, bersamaan dgn dX_norm1
        gpu_mm_df64(blk.X_norm1.val, 1, d_model, 0, blk.QKV_grad, d_head, 1, q,
                    blk.Wqkv_grad, w, d_model, d_head, R, 3 * n_head, true);
        gk_cabang_utama();
        // dX_norm1 += sum_z dQ_z W_z^T  -> SATU matmul, K = 3H x d_head bersegmen per z
        gpu_mm_df64(blk.QKV_grad, d_head, 1, 0, blk.Wqkv_val, 1, d_head, 0,
                    blk.X_norm1.grad, 0, R, d_model, 3 * n_head * d_head, 1, true, d_head, q, w);
        gk_cabang_gabung();
    }
#endif

    // X_norm1 = layer_norm(X_in, ln1) -> dX_in_result kontribusi #2 (akumulasi, double)
    gpu_layernorm_backward_dout(blk.X_norm1.grad, blk.ln1_g.val, blk.xhat1, blk.invstd1, dX_in_result, blk.ln1_g.grad, blk.ln1_b.grad, R, d_model);
}

inline void block_zero_grad(GpuBlock& blk) {
    for (auto& p : blk.Wq) param_zero_grad(p);
    for (auto& p : blk.Wk) param_zero_grad(p);
    for (auto& p : blk.Wv) param_zero_grad(p);
    param_zero_grad(blk.Wo); param_zero_grad(blk.ln1_g); param_zero_grad(blk.ln1_b);
    param_zero_grad(blk.ln2_g); param_zero_grad(blk.ln2_b);
    param_zero_grad(blk.Wff1); param_zero_grad(blk.bff1);
    param_zero_grad(blk.Wff2); param_zero_grad(blk.bff2);
}
inline void block_adagrad_step(GpuBlock& blk, float lr) {
    for (auto& p : blk.Wq) param_adagrad_step(p, lr);
    for (auto& p : blk.Wk) param_adagrad_step(p, lr);
    for (auto& p : blk.Wv) param_adagrad_step(p, lr);
    param_adagrad_step(blk.Wo, lr); param_adagrad_step(blk.ln1_g, lr); param_adagrad_step(blk.ln1_b, lr);
    param_adagrad_step(blk.ln2_g, lr); param_adagrad_step(blk.ln2_b, lr);
    param_adagrad_step(blk.Wff1, lr); param_adagrad_step(blk.bff1, lr);
    param_adagrad_step(blk.Wff2, lr); param_adagrad_step(blk.bff2, lr);
}
// `wd` (weight decay) diterapkan HANYA ke matriks bobot. Bias (`b*`) dan
// parameter LayerNorm (`ln*`) SENGAJA dikecualikan -- konvensi standar AdamW:
// keduanya bukan sumber overfitting, dan meredamnya justru merusak kalibrasi
// skala/pergeseran yang memang jadi tugas mereka.
inline void block_adam_step(GpuBlock& blk, double lr, int langkah_t, double wd = 0.0) {
    for (auto& p : blk.Wq) param_adam_step(p, lr, langkah_t, wd);
    for (auto& p : blk.Wk) param_adam_step(p, lr, langkah_t, wd);
    for (auto& p : blk.Wv) param_adam_step(p, lr, langkah_t, wd);
    param_adam_step(blk.Wo, lr, langkah_t, wd);
    param_adam_step(blk.Wff1, lr, langkah_t, wd);
    param_adam_step(blk.Wff2, lr, langkah_t, wd);
    // TANPA weight decay (bias & LayerNorm):
    param_adam_step(blk.ln1_g, lr, langkah_t); param_adam_step(blk.ln1_b, lr, langkah_t);
    param_adam_step(blk.ln2_g, lr, langkah_t); param_adam_step(blk.ln2_b, lr, langkah_t);
    param_adam_step(blk.bff1, lr, langkah_t);  param_adam_step(blk.bff2, lr, langkah_t);
}

#ifdef GK_SIMPAN_F32
constexpr int GK_NORMA_LOG_KAP = 1 << 18;   // 262.144 langkah (2 MB); bila penuh, ditumpahkan ke host sekali
// ============================================================================
// K3 (23 Des 2026): Adam TERLEBUR -- satu peluncuran untuk SEMUA parameter (dulu ~89 peluncuran per langkah). Tabel segmen
// (w, g, m, v, n, wd) dibangun sekali dan dibangun ulang bila jumlah blok berubah (growing). Tiap blok CUDA memegang satu
// potongan GK_ADAM_POTONG elemen dari satu segmen. Dgn simpanan float, val_master = val, jadi cukup satu w.
// Tipe hitung (uji_adam.cu, 5 langkah, gradien identik): -DGK_ADAM_HITUNG_F64 = double, identik BIT dgn jalur per-parameter,
// Adam 5,3 ms/langkah; BAWAAN float = beda 3e-7 relatif (<= 2 ulp float), Adam 0,85 ms (batas bandwidth) -- FP64 RTX 3060 1/64.
// ============================================================================
struct GkSegAdam { float* w; const float* g; float* m; float* v; int n; double wd; };
constexpr int GK_ADAM_POTONG = 4096;
#ifdef GK_ADAM_HITUNG_F64
typedef double gk_adam_t;
#else
typedef float gk_adam_t;
#endif
// K4: `skala` (host) x *klip (device, nullptr = 1) = faktor gradien yang DITUNDA (rata-rata batch 1/k & clip) -- gradien tak lagi
// diskalakan di tempat oleh ~89 peluncuran per tahap.
__global__ void gk_adam_lebur(const GkSegAdam* __restrict__ seg, const int2* __restrict__ potong, gk_adam_t lr, gk_adam_t b1,
                              gk_adam_t b2, gk_adam_t eps, gk_adam_t kb1, gk_adam_t kb2,
                              gk_adam_t skala = 1, const float* __restrict__ klip = nullptr) {
    const int2 pc = potong[blockIdx.x];
    const GkSegAdam s = seg[pc.x];
    const int akhir = min(s.n, pc.y + GK_ADAM_POTONG);
    const gk_adam_t wd = static_cast<gk_adam_t>(s.wd);
    const gk_adam_t fg = klip ? skala * static_cast<gk_adam_t>(*klip) : skala;
    for (int i = pc.y + threadIdx.x; i < akhir; i += blockDim.x) {
        const gk_adam_t g = static_cast<gk_adam_t>(s.g[i]) * fg;
        const gk_adam_t mm = b1 * static_cast<gk_adam_t>(s.m[i]) + (static_cast<gk_adam_t>(1) - b1) * g;
        const gk_adam_t vv = b2 * static_cast<gk_adam_t>(s.v[i]) + (static_cast<gk_adam_t>(1) - b2) * g * g;
        s.m[i] = static_cast<float>(mm);
        s.v[i] = static_cast<float>(vv);
        const gk_adam_t langkah = (mm / kb1) / (sqrt(vv / kb2) + eps);
        gk_adam_t w = static_cast<gk_adam_t>(s.w[i]);
        w -= lr * (langkah + wd * w);
        s.w[i] = static_cast<float>(w);
    }
}
// Jumlah kuadrat SEMUA gradien dlm satu peluncuran (tabel segmen yang sama). Urutan atomicAdd antar-blok bebas, sama seperti
// gk_sumsq_* lama (bukan sumber variasi baru).
__global__ void gk_sumsq_lebur(const GkSegAdam* __restrict__ seg, const int2* __restrict__ potong, double* total) {
    __shared__ double sh[256];
    const int2 pc = potong[blockIdx.x];
    const GkSegAdam s = seg[pc.x];
    const int akhir = min(s.n, pc.y + GK_ADAM_POTONG);
    double a = 0.0;
    for (int i = pc.y + threadIdx.x; i < akhir; i += blockDim.x) { const double v = s.g[i]; a += v * v; }
    sh[threadIdx.x] = a;
    __syncthreads();
    for (int l = 128; l > 0; l >>= 1) { if (threadIdx.x < l) sh[threadIdx.x] += sh[threadIdx.x + l]; __syncthreads(); }
    if (threadIdx.x == 0) atomicAdd(total, sh[0]);
}
// Norma = sqrt(sumsq) x skala tunda; faktor clip ditulis ke device, norma ke log device (dibaca host di akhir epoch).
__global__ void gk_klip_tunda(const double* sumsq, double skala, double max_norm, float* klip, double* log, int idx) {
    const double norma = sqrt(*sumsq) * skala;
    *klip = static_cast<float>((norma > max_norm && norma > 0.0) ? max_norm / norma : 1.0);
    if (log) log[idx] = norma;
}
__global__ void gk_tambah_loss(const float* loss, double* total) { *total += static_cast<double>(*loss); }
#if !defined(GK_ADAM_PER_PARAM)
#define GK_TUNDA 1   // K4 aktif: skala gradien ditunda, clip di device, loss & norma ditampung di device
#endif
#endif

// ============================================================================
// GpuModel -- level atas: embedding, blocks, layernorm akhir, W_out/b_out,
// cross-entropy. Mendukung GROWING (blocks.push_back + reinit readout),
// persis pola train.cpp.
// ============================================================================
struct GpuModel {
    int vocab_size, d_model, n_head, d_ff, seq_len;
    // Batching paralel (29 Sep 2026): buffer aktivasi dialokasi batch*seq_len baris;
    // n_aktif = jumlah urutan pada forward TERAKHIR (dipakai backward). Bawaan 1 = perilaku lama.
    int batch = 1, n_aktif = 1;
    GpuParamD emb_karakter;  // double: merangkap proyeksi keluaran (weight tying)
    GpuParam emb_posisi;
    std::vector<GpuBlock> blocks;
    GpuParam ln_akhir_g, ln_akhir_b, b_out;
    // W_out DIHAPUS -- weight tying, proyeksi keluaran memakai emb_karakter
    // (lihat gk_matmul_tied_* di gpu_kernels.cuh).
    float* mask = nullptr;

    DBuf X0;  // jalur residual -- double
    DBuf X_norm_akhir;  // double -- langsung nyambung ke W_out double
    float *invstd_akhir = nullptr, *xhat_akhir = nullptr;
    Buf logits_pre, logits;
    float* probs = nullptr;
    float* loss_scalar = nullptr;
    gk_r* dX_last = nullptr;  // jalur residual
    // Ruang kerja split-K buat gk_matmul_tied_backward_dx_partial. Dialokasi
    // SEKALI di sini (bukan tiap langkah) -- ukurannya cuma SPLIT_J*seq_len*d_model
    // double = ~1,6 MB di konfigurasi sekarang.
    gk_r* dx_parsial = nullptr;
    // Buffer persisten untuk gradient clipping tanpa sinkronisasi. Dulu
    // gpu_grad_norm() melakukan cudaMalloc + cudaFree TIAP langkah, plus
    // cudaMemcpy D2H yang memblokir. Sekarang dialokasi sekali di sini.
    double* d_sumsq = nullptr;
    double* d_skala_d = nullptr;
    float* d_skala_f = nullptr;
    int* d_token = nullptr;
    int* d_target = nullptr;
    float* d_bobot = nullptr;   // bobot loss per baris (SFT, 30 Sep 2026); lihat gpu_forward_batch
    float* d_loss_baris = nullptr;   // -log p per baris (SFT kontrastif, 2 Nov 2026)
    float* d_skala_baris = nullptr;  // pengali dlogits per baris (gpu_skala_dlogits_baris)
#ifdef GK_SIMPAN_F32
    GkSegAdam* d_seg_adam = nullptr; int2* d_potong_adam = nullptr; int n_potong_adam = 0; int n_blok_adam = -1; double wd_adam = -1.0;   // K3
    // A5 Muon: potongan Adam TANPA matriks blok (yang di-Muon); tabel segmen & potongan penuh tetap dipakai norma/clip.
    int2* d_potong_adam_saja = nullptr; int n_potong_adam_saja = 0;
    // K4: skala gradien tertunda (host), faktor clip (device) + apakah clip dipanggil sejak Adam terakhir, log norma device,
    // akumulator loss device, staging token ber-pinned (cincin 4 slot + event).
    double skala_tunda = 1.0; float* d_klip = nullptr; bool klip_aktif = false;
    double* d_norma_log = nullptr; int n_norma_log = 0; std::vector<double> norma_luap;
    double* d_loss_total = nullptr; bool loss_tunda = false;
    int* h_token_pin = nullptr; cudaEvent_t ev_token[4] = {}; int slot_token = 0;
#endif
};

// `batch` = kapasitas urutan paralel. Blok-bloknya WAJIB dibuat dengan batch yang sama
// (buat_gpu_block(..., batch)) -- pemanggil yang menambahkan blok.
inline GpuModel buat_gpu_model(const ModelConfig& cfg, int batch = 1) {
    GpuModel m;
    m.batch = batch;
    const int R = batch * cfg.seq_len;   // baris aktivasi total
    m.vocab_size = cfg.vocab_size; m.d_model = cfg.d_model; m.n_head = cfg.n_head;
    m.d_ff = cfg.d_ff; m.seq_len = cfg.seq_len;
    m.emb_karakter = alloc_param_d(cfg.vocab_size * cfg.d_model);
    m.emb_posisi = alloc_param(cfg.seq_len * cfg.d_model);
    m.ln_akhir_g = alloc_param(cfg.d_model); m.ln_akhir_b = alloc_param(cfg.d_model);
        m.b_out = alloc_param(cfg.vocab_size);

    CUDA_CHECK(gk_tetap(&m.mask, sizeof(float) * cfg.seq_len * cfg.seq_len));
    gpu_buat_causal_mask(m.mask, cfg.seq_len);

#if !(defined(GK_SIMPAN_F32) && defined(GK_MM_F32))   // kepala lewat matmul biasa (K2) tak butuh ruang kerja ini
    CUDA_CHECK(gk_tetap(&m.dx_parsial, sizeof(gk_r) * SPLIT_J * R * cfg.d_model));
#endif
    CUDA_CHECK(gk_tetap(&m.d_sumsq, sizeof(double)));
    CUDA_CHECK(gk_tetap(&m.d_skala_d, sizeof(double)));
    CUDA_CHECK(gk_tetap(&m.d_skala_f, sizeof(float)));

    m.X0 = alloc_dbuf(R * cfg.d_model);
    m.X_norm_akhir = alloc_dbuf(R * cfg.d_model);
    CUDA_CHECK(gk_tetap(&m.invstd_akhir, sizeof(float) * R));
    CUDA_CHECK(gk_tetap(&m.xhat_akhir, sizeof(float) * R * cfg.d_model));
#ifndef GK_SIMPAN_F32
    // logits_pre & probs tak dipakai sejak kepala terlebur (29 Sep); dialokasi di mode lama hanya demi test_batch_setara.cu.
    m.logits_pre = alloc_buf(R * cfg.vocab_size);
    CUDA_CHECK(gk_tetap(&m.probs, sizeof(float) * R * cfg.vocab_size));
#endif
#if defined(GK_LOGIT_TEMPAT) && defined(GK_SIMPAN_F32)
    // CE menimpa logit dgn dlogits di tempat (gpu_kepala_lebur.cuh): logits.val TAK dibaca lagi sesudah CE di jalur produksi.
    { m.logits.size = R * cfg.vocab_size; CUDA_CHECK(gk_tetap(&m.logits.val, sizeof(float) * R * cfg.vocab_size)); m.logits.grad = m.logits.val; }
#else
    m.logits = alloc_buf(R * cfg.vocab_size);
#endif
    CUDA_CHECK(gk_tetap(&m.loss_scalar, sizeof(float)));
    CUDA_CHECK(gk_tetap(&m.dX_last, sizeof(gk_r) * R * cfg.d_model));
    CUDA_CHECK(gk_tetap(&m.d_token, sizeof(int) * R));
    CUDA_CHECK(gk_tetap(&m.d_target, sizeof(int) * R));
    CUDA_CHECK(gk_tetap(&m.d_bobot, sizeof(float) * R));
    CUDA_CHECK(gk_tetap(&m.d_loss_baris, sizeof(float) * R));
    CUDA_CHECK(gk_tetap(&m.d_skala_baris, sizeof(float) * R));
#ifdef GK_SIMPAN_F32
    CUDA_CHECK(gk_tetap(&m.d_klip, sizeof(float)));
    CUDA_CHECK(gk_tetap(&m.d_norma_log, sizeof(double) * GK_NORMA_LOG_KAP));
    CUDA_CHECK(gk_tetap(&m.d_loss_total, sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&m.h_token_pin, sizeof(int) * 2 * R * 4));
    for (auto& e : m.ev_token) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
#endif
    return m;
}

// Reinit readout pas grow -- nilai baru dari CPU buat_model()-style init
// (dilempar dari luar, biar RNG-nya konsisten sama alur train.cpp).
// SETELAH WEIGHT TYING: yang direinit CUMA ln_akhir + b_out. `emb_karakter`
// (yang sekarang merangkap proyeksi keluaran) SENGAJA TIDAK direset -- isinya
// representasi token yang sudah dipelajari ronde sebelumnya, meresetnya akan
// membuang hasil itu. Beda dari sebelum tying, waktu `W_out` direinit penuh.
inline void gpu_reinit_readout(GpuModel& m, const TensorPtr& ln_g, const TensorPtr& ln_b,
                                const TensorPtr& b_out) {
    param_upload(m.ln_akhir_g, ln_g->nilai); param_upload(m.ln_akhir_b, ln_b->nilai);
    param_upload(m.b_out, b_out->nilai);
}

// Gradient clipping norma-global -- pola standar (bukan soal presisi, soal
// stabilitas): hitung norma L2 gradient SEMUA parameter jadi satu, kalau
// lebih besar dari max_norm, skalakan SEMUA gradient turun proporsional.
#ifdef GK_SIMPAN_F32
inline void gk_adam_siapkan(GpuModel& m, double wd);
inline void gk_pastikan_tabel(GpuModel& m) {
    if (m.n_blok_adam != (int)m.blocks.size()) gk_adam_siapkan(m, m.wd_adam < 0 ? 0.0 : m.wd_adam);
}
#endif
#ifdef GK_TUNDA
// K4: norma dari gradien MENTAH x skala tunda, satu peluncuran, tanpa cudaMalloc/cudaFree per langkah.
inline void gk_sumsq_semua(GpuModel& m) {
    gk_pastikan_tabel(m);
    CUDA_CHECK(cudaMemsetAsync(m.d_sumsq, 0, sizeof(double)));
    gk_sumsq_lebur<<<m.n_potong_adam, 256>>>(m.d_seg_adam, m.d_potong_adam, m.d_sumsq);
}
// Versi TANPA sinkronisasi: faktor clip dihitung & disimpan di device, norma dicatat di log device. Ambil dgn gpu_ambil_norma.
inline void gpu_clip_grad_norm_tunda(GpuModel& m, double max_norm) { GK_JAM("lain: clip_grad_norm_tunda");
    gk_sumsq_semua(m);
    if (m.n_norma_log == GK_NORMA_LOG_KAP) {   // tumpah ke host (sekali per 262rb langkah)
        std::vector<double> t(GK_NORMA_LOG_KAP);
        CUDA_CHECK(cudaMemcpy(t.data(), m.d_norma_log, sizeof(double) * GK_NORMA_LOG_KAP, cudaMemcpyDeviceToHost));
        m.norma_luap.insert(m.norma_luap.end(), t.begin(), t.end()); m.n_norma_log = 0;
    }
    gk_klip_tunda<<<1, 1>>>(m.d_sumsq, m.skala_tunda, max_norm, m.d_klip, m.d_norma_log, m.n_norma_log++);
    m.klip_aktif = true;
}
// Semua norma sejak panggilan terakhir (urutan langkah), lalu log dikosongkan.
inline std::vector<double> gpu_ambil_norma(GpuModel& m) {
    std::vector<double> v = m.norma_luap, t(m.n_norma_log);
    if (m.n_norma_log) CUDA_CHECK(cudaMemcpy(t.data(), m.d_norma_log, sizeof(double) * m.n_norma_log, cudaMemcpyDeviceToHost));
    v.insert(v.end(), t.begin(), t.end());
    m.norma_luap.clear(); m.n_norma_log = 0;
    return v;
}
// Loss tertunda: selama aktif, gpu_forward_batch (tanpa loss_baris) menambah loss ke akumulator device & mengembalikan 0.
inline void gpu_loss_tunda_mulai(GpuModel& m) { CUDA_CHECK(cudaMemset(m.d_loss_total, 0, sizeof(double))); m.loss_tunda = true; }
inline double gpu_loss_tunda_ambil(GpuModel& m) {
    double t; CUDA_CHECK(cudaMemcpy(&t, m.d_loss_total, sizeof(double), cudaMemcpyDeviceToHost)); return t;
}
inline double gpu_loss_tunda_selesai(GpuModel& m) { const double t = gpu_loss_tunda_ambil(m); m.loss_tunda = false; return t; }
#endif
inline double gpu_grad_norm(GpuModel& m) {
#ifdef GK_TUNDA
    gk_sumsq_semua(m);
    double t; CUDA_CHECK(cudaMemcpy(&t, m.d_sumsq, sizeof(double), cudaMemcpyDeviceToHost));
    return std::sqrt(t) * m.skala_tunda;
#endif
    double* d_total; CUDA_CHECK(cudaMalloc(&d_total, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_total, 0, sizeof(double)));
    gpu_sumsq_d(m.emb_karakter.grad, d_total, m.emb_karakter.size);
    gpu_sumsq_f(m.emb_posisi.grad, d_total, m.emb_posisi.size);
    gpu_sumsq_f(m.ln_akhir_g.grad, d_total, m.ln_akhir_g.size);
    gpu_sumsq_f(m.ln_akhir_b.grad, d_total, m.ln_akhir_b.size);

    gpu_sumsq_f(m.b_out.grad, d_total, m.b_out.size);
    for (auto& blk : m.blocks) {
        for (auto& p : blk.Wq) gpu_sumsq_f(p.grad, d_total, p.size);
        for (auto& p : blk.Wk) gpu_sumsq_f(p.grad, d_total, p.size);
        for (auto& p : blk.Wv) gpu_sumsq_f(p.grad, d_total, p.size);
        gpu_sumsq_f(blk.Wo.grad, d_total, blk.Wo.size);
        gpu_sumsq_f(blk.ln1_g.grad, d_total, blk.ln1_g.size);
        gpu_sumsq_f(blk.ln1_b.grad, d_total, blk.ln1_b.size);
        gpu_sumsq_f(blk.ln2_g.grad, d_total, blk.ln2_g.size);
        gpu_sumsq_f(blk.ln2_b.grad, d_total, blk.ln2_b.size);
        gpu_sumsq_f(blk.Wff1.grad, d_total, blk.Wff1.size);
        gpu_sumsq_f(blk.bff1.grad, d_total, blk.bff1.size);
        gpu_sumsq_f(blk.Wff2.grad, d_total, blk.Wff2.size);
        gpu_sumsq_f(blk.bff2.grad, d_total, blk.bff2.size);
    }
    double total;
    CUDA_CHECK(cudaMemcpy(&total, d_total, sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_total);
    return std::sqrt(total);
}
// Varian TANPA sinkronisasi host -- **DIUKUR & TIDAK DIPAKAI (21 Agu 2026)**.
//
// Hipotesisnya: `cudaMemcpy` D2H di gpu_grad_norm memblokir CPU sampai seluruh antrean
// GPU selesai, tiap langkah optimizer, jadi menghapusnya harusnya mempercepat.
// TERBANTAH oleh pengukuran loop realistis (tanpa sync antar-tahap, 3 putaran
// diselang-seling): clip via host 23,5 ms/chunk vs clip di device 24,1 ms/chunk --
// versi "tanpa stall" justru 0,6 ms LEBIH LAMBAT, konsisten di ketiga putaran.
//
// Sebabnya: GPU-nya sudah jenuh. CPU mengantre kernel lebih cepat daripada GPU
// mengeksekusinya, jadi stall D2H tidak memakan waktu nyata -- sementara ongkos
// tambahannya nyata (kernel penskalaan SELALU diluncurkan walau skala 1,0, dan
// pemangkasan sesungguhnya cuma terjadi di ~1% langkah).
//
// Dipertahankan, tidak dihapus: di GPU yang jauh lebih cepat (mis. L4 di Colab untuk
// A10) keseimbangan ini bisa berbalik, dan perbandingannya sudah tersedia di
// engine_gpu/profil_langkah.cu.
inline void gpu_clip_grad_norm_device(GpuModel& m, double max_norm) {
    CUDA_CHECK(cudaMemsetAsync(m.d_sumsq, 0, sizeof(double)));
    gpu_sumsq_d(m.emb_karakter.grad, m.d_sumsq, m.emb_karakter.size);
    gpu_sumsq_f(m.emb_posisi.grad, m.d_sumsq, m.emb_posisi.size);
    gpu_sumsq_f(m.ln_akhir_g.grad, m.d_sumsq, m.ln_akhir_g.size);
    gpu_sumsq_f(m.ln_akhir_b.grad, m.d_sumsq, m.ln_akhir_b.size);
    gpu_sumsq_f(m.b_out.grad, m.d_sumsq, m.b_out.size);
    for (auto& blk : m.blocks) {
        for (auto& p : blk.Wq) gpu_sumsq_f(p.grad, m.d_sumsq, p.size);
        for (auto& p : blk.Wk) gpu_sumsq_f(p.grad, m.d_sumsq, p.size);
        for (auto& p : blk.Wv) gpu_sumsq_f(p.grad, m.d_sumsq, p.size);
        gpu_sumsq_f(blk.Wo.grad, m.d_sumsq, blk.Wo.size);
        gpu_sumsq_f(blk.ln1_g.grad, m.d_sumsq, blk.ln1_g.size);
        gpu_sumsq_f(blk.ln1_b.grad, m.d_sumsq, blk.ln1_b.size);
        gpu_sumsq_f(blk.ln2_g.grad, m.d_sumsq, blk.ln2_g.size);
        gpu_sumsq_f(blk.ln2_b.grad, m.d_sumsq, blk.ln2_b.size);
        gpu_sumsq_f(blk.Wff1.grad, m.d_sumsq, blk.Wff1.size);
        gpu_sumsq_f(blk.bff1.grad, m.d_sumsq, blk.bff1.size);
        gpu_sumsq_f(blk.Wff2.grad, m.d_sumsq, blk.Wff2.size);
        gpu_sumsq_f(blk.bff2.grad, m.d_sumsq, blk.bff2.size);
    }
    gk_hitung_skala_clip<<<1, 1>>>(m.d_sumsq, max_norm, m.d_skala_f, m.d_skala_d);

    gpu_scale_inplace_d_dev(m.emb_karakter.grad, m.d_skala_d, m.emb_karakter.size);
    gpu_scale_inplace_f_dev(m.emb_posisi.grad, m.d_skala_f, m.emb_posisi.size);
    gpu_scale_inplace_f_dev(m.ln_akhir_g.grad, m.d_skala_f, m.ln_akhir_g.size);
    gpu_scale_inplace_f_dev(m.ln_akhir_b.grad, m.d_skala_f, m.ln_akhir_b.size);

    gpu_scale_inplace_f_dev(m.b_out.grad, m.d_skala_f, m.b_out.size);
    for (auto& blk : m.blocks) {
        for (auto& p : blk.Wq) gpu_scale_inplace_f_dev(p.grad, m.d_skala_f, p.size);
        for (auto& p : blk.Wk) gpu_scale_inplace_f_dev(p.grad, m.d_skala_f, p.size);
        for (auto& p : blk.Wv) gpu_scale_inplace_f_dev(p.grad, m.d_skala_f, p.size);
        gpu_scale_inplace_f_dev(blk.Wo.grad, m.d_skala_f, blk.Wo.size);
        gpu_scale_inplace_f_dev(blk.ln1_g.grad, m.d_skala_f, blk.ln1_g.size);
        gpu_scale_inplace_f_dev(blk.ln1_b.grad, m.d_skala_f, blk.ln1_b.size);
        gpu_scale_inplace_f_dev(blk.ln2_g.grad, m.d_skala_f, blk.ln2_g.size);
        gpu_scale_inplace_f_dev(blk.ln2_b.grad, m.d_skala_f, blk.ln2_b.size);
        gpu_scale_inplace_f_dev(blk.Wff1.grad, m.d_skala_f, blk.Wff1.size);
        gpu_scale_inplace_f_dev(blk.bff1.grad, m.d_skala_f, blk.bff1.size);
        gpu_scale_inplace_f_dev(blk.Wff2.grad, m.d_skala_f, blk.Wff2.size);
        gpu_scale_inplace_f_dev(blk.bff2.grad, m.d_skala_f, blk.bff2.size);
    }
}

// Jalur PRODUKSI: norma ditarik ke host, penskalaan dilewati sama sekali kalau tidak
// ada yang perlu dipangkas (~99% langkah). Lihat catatan di gpu_clip_grad_norm_device
// kenapa versi "tanpa sinkronisasi" justru lebih lambat di mesin ini.
// Mengembalikan norma SEBELUM dipangkas (3 Nov 2026, audit: ambang 200 tak pernah diperiksa sejak d_model 96 batch 1).
inline double gpu_clip_grad_norm(GpuModel& m, double max_norm) {
#ifdef GK_TUNDA
    {   // versi bersinkronisasi (mengembalikan norma): faktor clip tetap diterapkan lewat Adam
        const double norma = gpu_grad_norm(m);
        const float f = static_cast<float>((norma > max_norm && norma > 0.0) ? max_norm / norma : 1.0);
        CUDA_CHECK(cudaMemcpy(m.d_klip, &f, sizeof(float), cudaMemcpyHostToDevice));
        m.klip_aktif = true;
        return norma;
    }
#endif
    double norm = gpu_grad_norm(m);
    if (norm <= max_norm || norm == 0.0) return norm;
    double skala_d = max_norm / norm;
    float skala_f = static_cast<float>(skala_d);
    gpu_scale_inplace_d(m.emb_karakter.grad, skala_d, m.emb_karakter.size);
    gpu_scale_inplace_f(m.emb_posisi.grad, skala_f, m.emb_posisi.size);
    gpu_scale_inplace_f(m.ln_akhir_g.grad, skala_f, m.ln_akhir_g.size);
    gpu_scale_inplace_f(m.ln_akhir_b.grad, skala_f, m.ln_akhir_b.size);
    gpu_scale_inplace_f(m.b_out.grad, skala_f, m.b_out.size);
    for (auto& blk : m.blocks) {
        for (auto& p : blk.Wq) gpu_scale_inplace_f(p.grad, skala_f, p.size);
        for (auto& p : blk.Wk) gpu_scale_inplace_f(p.grad, skala_f, p.size);
        for (auto& p : blk.Wv) gpu_scale_inplace_f(p.grad, skala_f, p.size);
        gpu_scale_inplace_f(blk.Wo.grad, skala_f, blk.Wo.size);
        gpu_scale_inplace_f(blk.ln1_g.grad, skala_f, blk.ln1_g.size);
        gpu_scale_inplace_f(blk.ln1_b.grad, skala_f, blk.ln1_b.size);
        gpu_scale_inplace_f(blk.ln2_g.grad, skala_f, blk.ln2_g.size);
        gpu_scale_inplace_f(blk.ln2_b.grad, skala_f, blk.ln2_b.size);
        gpu_scale_inplace_f(blk.Wff1.grad, skala_f, blk.Wff1.size);
        gpu_scale_inplace_f(blk.bff1.grad, skala_f, blk.bff1.size);
        gpu_scale_inplace_f(blk.Wff2.grad, skala_f, blk.Wff2.size);
        gpu_scale_inplace_f(blk.bff2.grad, skala_f, blk.bff2.size);
    }
    return norm;
}
// Skala SEMUA gradient tanpa syarat (beda dari clip -- ini buat RATA-RATAKAN
// gradient accumulation, dipanggil SEKALI per grup batch, skala = 1/K).
inline void gpu_scale_all_grad(GpuModel& m, double skala_d) {
#ifdef GK_TUNDA
    m.skala_tunda *= skala_d;   // K4: diterapkan di Adam (dan di norma), tanpa menyentuh gradien
    return;
#endif
    float skala_f = static_cast<float>(skala_d);
    gpu_scale_inplace_d(m.emb_karakter.grad, skala_d, m.emb_karakter.size);
    gpu_scale_inplace_f(m.emb_posisi.grad, skala_f, m.emb_posisi.size);
    gpu_scale_inplace_f(m.ln_akhir_g.grad, skala_f, m.ln_akhir_g.size);
    gpu_scale_inplace_f(m.ln_akhir_b.grad, skala_f, m.ln_akhir_b.size);

    gpu_scale_inplace_f(m.b_out.grad, skala_f, m.b_out.size);
    for (auto& blk : m.blocks) {
        for (auto& p : blk.Wq) gpu_scale_inplace_f(p.grad, skala_f, p.size);
        for (auto& p : blk.Wk) gpu_scale_inplace_f(p.grad, skala_f, p.size);
        for (auto& p : blk.Wv) gpu_scale_inplace_f(p.grad, skala_f, p.size);
        gpu_scale_inplace_f(blk.Wo.grad, skala_f, blk.Wo.size);
        gpu_scale_inplace_f(blk.ln1_g.grad, skala_f, blk.ln1_g.size);
        gpu_scale_inplace_f(blk.ln1_b.grad, skala_f, blk.ln1_b.size);
        gpu_scale_inplace_f(blk.ln2_g.grad, skala_f, blk.ln2_g.size);
        gpu_scale_inplace_f(blk.ln2_b.grad, skala_f, blk.ln2_b.size);
        gpu_scale_inplace_f(blk.Wff1.grad, skala_f, blk.Wff1.size);
        gpu_scale_inplace_f(blk.bff1.grad, skala_f, blk.bff1.size);
        gpu_scale_inplace_f(blk.Wff2.grad, skala_f, blk.Wff2.size);
        gpu_scale_inplace_f(blk.bff2.grad, skala_f, blk.bff2.size);
    }
}

inline void gpu_zero_all_grad(GpuModel& m) {
    param_zero_grad_d(m.emb_karakter); param_zero_grad(m.emb_posisi);
    param_zero_grad(m.ln_akhir_g); param_zero_grad(m.ln_akhir_b);
    param_zero_grad(m.b_out);
    for (auto& blk : m.blocks) block_zero_grad(blk);
}
inline void gpu_adagrad_step_model(GpuModel& m, float lr) {
    param_adagrad_step_d(m.emb_karakter, static_cast<double>(lr)); param_adagrad_step(m.emb_posisi, lr);
    param_adagrad_step(m.ln_akhir_g, lr); param_adagrad_step(m.ln_akhir_b, lr);
    param_adagrad_step(m.b_out, lr);
    for (auto& blk : m.blocks) block_adagrad_step(blk, lr);
}
#ifdef GK_SIMPAN_F32
// Urutan & aturan wd SAMA dgn jalur per-parameter di bawah: matriks bobot (emb_karakter, Wq/Wk/Wv, Wo, Wff1, Wff2) di-decay,
// bias / LayerNorm / emb_posisi tidak.
inline void gk_adam_siapkan(GpuModel& m, double wd) {
    std::vector<GkSegAdam> seg;
    std::vector<char> muon;   // A5: 1 = matriks blok (di-Muon bila gk_muon) -> tak masuk potongan Adam-saja
    auto tambah = [&](GpuParam& p, double w, char mu = 0) { seg.push_back({p.val, p.grad, p.m, p.akum, p.size, w}); muon.push_back(mu); };
    seg.push_back({m.emb_karakter.val, m.emb_karakter.grad, m.emb_karakter.m, m.emb_karakter.akum, m.emb_karakter.size, wd});
    muon.push_back(0);
    tambah(m.emb_posisi, 0); tambah(m.ln_akhir_g, 0); tambah(m.ln_akhir_b, 0); tambah(m.b_out, 0);
    for (auto& blk : m.blocks) {
        for (auto& p : blk.Wq) tambah(p, wd, 1);
        for (auto& p : blk.Wk) tambah(p, wd, 1);
        for (auto& p : blk.Wv) tambah(p, wd, 1);
        tambah(blk.Wo, wd, 1); tambah(blk.Wff1, wd, 1); tambah(blk.Wff2, wd, 1);
        tambah(blk.ln1_g, 0); tambah(blk.ln1_b, 0); tambah(blk.ln2_g, 0); tambah(blk.ln2_b, 0);
        tambah(blk.bff1, 0); tambah(blk.bff2, 0);
    }
    std::vector<int2> pot, pot_saja;
    for (int i = 0; i < (int)seg.size(); ++i)
        for (int a = 0; a < seg[i].n; a += GK_ADAM_POTONG) { pot.push_back(make_int2(i, a)); if (!muon[i]) pot_saja.push_back(make_int2(i, a)); }
    if (m.d_seg_adam) { cudaFree(m.d_seg_adam); cudaFree(m.d_potong_adam); }
    if (m.d_potong_adam_saja) { cudaFree(m.d_potong_adam_saja); m.d_potong_adam_saja = nullptr; }
    CUDA_CHECK(cudaMalloc(&m.d_seg_adam, sizeof(GkSegAdam) * seg.size()));
    CUDA_CHECK(cudaMalloc(&m.d_potong_adam, sizeof(int2) * pot.size()));
    CUDA_CHECK(cudaMemcpy(m.d_seg_adam, seg.data(), sizeof(GkSegAdam) * seg.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(m.d_potong_adam, pot.data(), sizeof(int2) * pot.size(), cudaMemcpyHostToDevice));
    if (gk_muon) {
        CUDA_CHECK(cudaMalloc(&m.d_potong_adam_saja, sizeof(int2) * pot_saja.size()));
        CUDA_CHECK(cudaMemcpy(m.d_potong_adam_saja, pot_saja.data(), sizeof(int2) * pot_saja.size(), cudaMemcpyHostToDevice));
        m.n_potong_adam_saja = (int)pot_saja.size();
    }
    m.n_potong_adam = (int)pot.size(); m.n_blok_adam = (int)m.blocks.size(); m.wd_adam = wd;
}
#endif
#if defined(GK_SIMPAN_F32) && defined(GK_MM_V3)
#include "gpu_muon.cuh"   // A5 (31 Des 2026)
#endif
inline void gpu_adam_step_model(GpuModel& m, double lr, int langkah_t, double wd = 0.0) { GK_JAM("lain: adam_step_model");
#if !(defined(GK_SIMPAN_F32) && defined(GK_MM_V3) && defined(GK_TUNDA))
    if (gk_muon) { std::cerr << "!! Muon (A5) butuh build p2/p3 (GK_SIMPAN_F32 + GK_MM_V3, sinkronisasi ditunda)\n"; std::exit(1); }
#endif
#if defined(GK_SIMPAN_F32) && !defined(GK_ADAM_PER_PARAM)   // GK_ADAM_PER_PARAM: jalur lama, hanya utk uji_adam.cu
    // wd tertanam di tabel -> bangun ulang juga bila wd berubah (praktiknya tetap sepanjang run).
    if (m.n_blok_adam != (int)m.blocks.size() || wd != m.wd_adam) gk_adam_siapkan(m, wd);
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const double kb1 = 1.0 - std::pow(b1, langkah_t), kb2 = 1.0 - std::pow(b2, langkah_t);
#ifdef GK_TUNDA
#ifdef GK_MM_V3
    if (gk_muon) {   // A5: Adam hanya utk non-matriks-blok (kernel & aritmetika per elemen sama), matriks blok lewat Muon
        if (!m.d_potong_adam_saja) gk_adam_siapkan(m, wd);
        gk_adam_lebur<<<m.n_potong_adam_saja, 256>>>(m.d_seg_adam, m.d_potong_adam_saja, (gk_adam_t)lr, (gk_adam_t)b1,
                                                     (gk_adam_t)b2, (gk_adam_t)eps, (gk_adam_t)kb1, (gk_adam_t)kb2,
                                                     (gk_adam_t)m.skala_tunda, m.klip_aktif ? m.d_klip : nullptr);
        gk_muon_langkah(m, lr, wd, m.skala_tunda, m.klip_aktif ? m.d_klip : nullptr);
        m.skala_tunda = 1.0; m.klip_aktif = false;
        return;
    }
#endif
    gk_adam_lebur<<<m.n_potong_adam, 256>>>(m.d_seg_adam, m.d_potong_adam, (gk_adam_t)lr, (gk_adam_t)b1, (gk_adam_t)b2,
                                            (gk_adam_t)eps, (gk_adam_t)kb1, (gk_adam_t)kb2,
                                            (gk_adam_t)m.skala_tunda, m.klip_aktif ? m.d_klip : nullptr);
    m.skala_tunda = 1.0; m.klip_aktif = false;
#else
    gk_adam_lebur<<<m.n_potong_adam, 256>>>(m.d_seg_adam, m.d_potong_adam, (gk_adam_t)lr, (gk_adam_t)b1, (gk_adam_t)b2,
                                            (gk_adam_t)eps, (gk_adam_t)kb1, (gk_adam_t)kb2);
#endif
    return;
#endif
    // emb_karakter DI-decay: dia matriks bobot, dan sesudah weight tying dia
    // merangkap proyeksi keluaran -- parameter terbesar sekaligus paling rawan
    // menghafal (78% anggaran model ada di sini).
    param_adam_step_d(m.emb_karakter, lr, langkah_t, wd);
    // emb_posisi TIDAK di-decay: cuma 64 posisi, bukan sumber overfitting.
    param_adam_step(m.emb_posisi, lr, langkah_t);
    param_adam_step(m.ln_akhir_g, lr, langkah_t); param_adam_step(m.ln_akhir_b, lr, langkah_t);
    param_adam_step(m.b_out, lr, langkah_t);
    for (auto& blk : m.blocks) block_adam_step(blk, lr, langkah_t, wd);
}

// Batched: token_id/target_id berisi n_seq urutan berurutan (n_seq*seq_len elemen), n_seq <= m.batch.
// Loss = JUMLAH cross-entropy atas SEMUA n_seq*seq_len baris (sama seperti versi satu urutan
// yang juga menjumlah, bukan merata-rata) -- jadi gradiennya = jumlah gradien per urutan.
// `bobot` (HOST, n_seq*seq_len float 0/1, opsional -- SFT 30 Sep 2026): baris berbobot 0 tak ikut loss
// dan gradiennya nol. nullptr = semua baris ikut (perilaku lama persis).
// `loss_baris` (HOST, opsional, 2 Nov 2026): diisi -log p(target) per baris (0 utk baris berbobot 0).
inline float gpu_forward_batch(GpuModel& m, const int* token_id, const int* target_id, int n_seq,
                               const float* bobot = nullptr, float* loss_baris = nullptr) {
    if (n_seq < 1 || n_seq > m.batch) { std::cerr << "gpu_forward_batch: n_seq " << n_seq << " di luar kapasitas " << m.batch << "\n"; std::exit(1); }
    int R = n_seq * m.seq_len, d_model = m.d_model;
    m.n_aktif = n_seq;
#ifdef GK_TUNDA
    {   // K4: salin lewat slot pinned + cudaMemcpyAsync -> CPU tak menunggu GPU menghabiskan langkah sebelumnya.
        const int slot = m.slot_token; m.slot_token = (slot + 1) % 4;
        const int kap = m.batch * m.seq_len;
        int* h = m.h_token_pin + (size_t)slot * 2 * kap;
        CUDA_CHECK(cudaEventSynchronize(m.ev_token[slot]));   // slot ini sudah selesai disalin 4 langkah lalu
        std::memcpy(h, token_id, sizeof(int) * R); std::memcpy(h + kap, target_id, sizeof(int) * R);
        CUDA_CHECK(cudaMemcpyAsync(m.d_token, h, sizeof(int) * R, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyAsync(m.d_target, h + kap, sizeof(int) * R, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(m.ev_token[slot]));
    }
#else
    CUDA_CHECK(cudaMemcpy(m.d_token, token_id, sizeof(int) * R, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(m.d_target, target_id, sizeof(int) * R, cudaMemcpyHostToDevice));
#endif
    if (bobot) CUDA_CHECK(cudaMemcpy(m.d_bobot, bobot, sizeof(float) * R, cudaMemcpyHostToDevice));

    gpu_embed_forward_tied_rows(m.emb_karakter.val, m.emb_posisi.val, m.d_token, m.X0.val, R, m.seq_len, d_model);

    const gk_r* X_cur = m.X0.val;
    for (auto& blk : m.blocks) {
        forward_block(blk, X_cur, m.mask, n_seq);
        X_cur = blk.X_out;
    }

    gpu_layernorm_forward_dd(X_cur, m.ln_akhir_g.val, m.ln_akhir_b.val, m.X_norm_akhir.val, m.invstd_akhir, m.xhat_akhir, R, d_model);
    // Weight tying: proyeksi keluaran pakai emb_karakter (transposnya, tanpa dimaterialisasi)
    // Kepala terlebur (29 Sep 2026, gpu_kepala_lebur.cuh): bias di dalam kernel proyeksi, CE
    // langsung menulis dlogits = softmax - onehot ke logits.grad (probs & logits_pre tak dipakai).
    // Forward validasi pun menulis logits.grad -- tak berbahaya, itu gradien aktivasi.
    gpu_matmul_tied_forward_bias(m.X_norm_akhir.val, m.emb_karakter.val, m.b_out.val, m.logits.val, R, d_model, m.vocab_size);
    gpu_ce_lebur(m.logits.val, m.d_target, m.logits.grad, m.loss_scalar, R, m.vocab_size, bobot ? m.d_bobot : nullptr,
                 loss_baris ? m.d_loss_baris : nullptr);

#ifdef GK_TUNDA
    if (m.loss_tunda && !loss_baris) { gk_tambah_loss<<<1, 1>>>(m.loss_scalar, m.d_loss_total); return 0.0f; }
#endif
    float loss_host;
    CUDA_CHECK(cudaMemcpy(&loss_host, m.loss_scalar, sizeof(float), cudaMemcpyDeviceToHost));
    if (loss_baris) CUDA_CHECK(cudaMemcpy(loss_baris, m.d_loss_baris, sizeof(float) * R, cudaMemcpyDeviceToHost));
    return loss_host;
}

// Kalikan dlogits (logits.grad dari forward terakhir) per baris dengan `skala` (HOST, n_aktif*seq_len float).
// Dipanggil di antara gpu_forward_batch dan gpu_backward -> gradien = sum_i skala_i * grad(-log p baris i).
inline void gpu_skala_dlogits_baris(GpuModel& m, const float* skala) {
    const int R = m.n_aktif * m.seq_len;
    CUDA_CHECK(cudaMemcpy(m.d_skala_baris, skala, sizeof(float) * R, cudaMemcpyHostToDevice));
    gpu_skala_baris(m.logits.grad, m.d_skala_baris, R, m.vocab_size);
}

// token_id/target_id: HOST int vector, panjang seq_len. Loss dikembalikan
// (host float, satu-satunya download di tengah -- buat logging).
inline float gpu_forward(GpuModel& m, const std::vector<int>& token_id, const std::vector<int>& target_id) {
    return gpu_forward_batch(m, token_id.data(), target_id.data(), 1);
}

// Upload SELURUH nilai model dari CPU (model.hpp) ke GpuModel -- dipakai
// buat init (titik awal presisi float SETARA CPU double) di test korektnes
// MAUPUN benchmark (CPU model cuma dipakai sekali buat kasih nilai awal
// yang valid, gak ikut training).
inline void gpu_upload_model_from_cpu(GpuModel& gm, ModelTransformer& cpu) {
    // A2 (27 Des 2026): jenis norma berlaku SE-PROSES (gk_norma_rms). Semua model dalam satu proses (mis. DPO: kebijakan +
    // acuan) wajib berjenis sama; campuran dihentikan keras alih-alih diam-diam memakai norma yang salah.
    {
        static int jenis = -1;
        if (jenis >= 0 && jenis != (int)cpu.rms) {
            std::cerr << "!! model ber-norma campuran (LayerNorm + RMSNorm) dalam satu proses -- tidak didukung\n"; std::exit(1);
        }
        jenis = (int)cpu.rms; gk_norma_rms = cpu.rms;
        static int jenis_ffn = -1;   // A3: FFN SwiGLU juga se-proses (bentuk blok dibuat dari gk_ffn_swiglu)
        if ((jenis_ffn >= 0 && jenis_ffn != (int)cpu.swiglu) || gk_ffn_swiglu != cpu.swiglu) {
            std::cerr << "!! FFN campuran (ReLU + SwiGLU) dalam satu proses, atau gk_ffn_swiglu tak diisi dari model -- tidak didukung\n";
            std::exit(1);
        }
        jenis_ffn = (int)cpu.swiglu;
        static int jenis_rope = -1;   // A4: RoPE juga se-proses (blok dibuat dari gk_rope)
        if ((jenis_rope >= 0 && jenis_rope != (int)cpu.rope) || gk_rope != cpu.rope
            || (!gm.blocks.empty() && gm.blocks[0].rope != cpu.rope)) {
            std::cerr << "!! posisi campuran (emb_posisi + RoPE) dalam satu proses, atau gk_rope tak diisi dari model SEBELUM "
                         "buat_gpu_block -- tidak didukung (exe ini mungkin belum mendukung RoPE)\n";
            std::exit(1);
        }
        jenis_rope = (int)cpu.rope;
    }
    param_upload_d(gm.emb_karakter, cpu.emb_karakter->nilai);
    param_upload(gm.emb_posisi, cpu.emb_posisi->nilai);
    param_upload(gm.ln_akhir_g, cpu.ln_akhir_gamma->nilai);
    param_upload(gm.ln_akhir_b, cpu.ln_akhir_beta->nilai);

    param_upload(gm.b_out, cpu.b_out->nilai);
    for (size_t i = 0; i < cpu.blocks.size(); ++i) upload_block_from_cpu(gm.blocks[i], cpu.blocks[i]);
}

// nolkan_grad_dulu=false -- buat GRADIENT ACCUMULATION (efek setara batching,
// lihat komentar di test_gpu_trajectory_full.cu): grad PARAMETER (bukan
// buffer cache internal, itu tetap selalu dinolkan) TIDAK dinolkan, biar
// numpuk lintas beberapa chunk sebelum optimizer step (rata-rata gradient
// atas beberapa sample, persis efek batch, meredam noise per-sample).
// ============================================================================
// UNDUH bobot GPU -> ModelTransformer CPU (kebalikan gpu_upload_model_from_cpu).
// Ini fondasi buat DUA fitur produksi sekaligus, TANPA nulis ulang logika yang
// udah terverifikasi di sisi CPU:
//   1. Checkpoint -- unduh lalu panggil simpan_model() yang SUDAH ADA, jadi
//      format file-nya DIJAMIN identik sama checkpoint bikinan train.cpp
//      (bisa saling tukar, gak ada resiko salah urutan/skema).
//   2. Generate teks -- unduh lalu panggil generate_teks() yang SUDAH ADA.
//      Generate butuh panjang jendela VARIABEL (< seq_len pas awal) dan
//      sampling discrete_distribution; nulis ulang itu di GPU beresiko beda
//      halus, sementara untungnya nol -- generate cuma 60 token sekali per
//      epoch, waktunya gak kerasa.
// val_master (double) yang diunduh, bukan val (float) -- itu sumber kebenaran.
// ============================================================================
inline void param_download(GpuParam& p, std::vector<double>& v) { gk_unduh(v.data(), p.val_master, v.size()); }
inline void param_download_d(GpuParamD& p, std::vector<double>& v) { gk_unduh(v.data(), p.val, v.size()); }
inline void download_block_to_cpu(GpuBlock& blk, TransformerBlock& cpu) {
    for (size_t h = 0; h < blk.Wq.size(); ++h) {
        param_download(blk.Wq[h], cpu.W_q[h]->nilai);
        param_download(blk.Wk[h], cpu.W_k[h]->nilai);
        param_download(blk.Wv[h], cpu.W_v[h]->nilai);
    }
    param_download(blk.Wo, cpu.W_o->nilai);
    param_download(blk.ln1_g, cpu.ln1_gamma->nilai); param_download(blk.ln1_b, cpu.ln1_beta->nilai);
    param_download(blk.ln2_g, cpu.ln2_gamma->nilai); param_download(blk.ln2_b, cpu.ln2_beta->nilai);
    param_download(blk.Wff1, cpu.W_ff1->nilai); param_download(blk.bff1, cpu.b_ff1->nilai);
    param_download(blk.Wff2, cpu.W_ff2->nilai); param_download(blk.bff2, cpu.b_ff2->nilai);
}
// PRASYARAT: `cpu` harus sudah dialokasi dengan bentuk yang SAMA (jumlah block,
// dimensi) -- fungsi ini cuma nyalin nilai, gak ngalokasi ulang.
inline void gpu_download_model_to_cpu(GpuModel& gm, ModelTransformer& cpu) {
    param_download_d(gm.emb_karakter, cpu.emb_karakter->nilai);
    param_download(gm.emb_posisi, cpu.emb_posisi->nilai);
    param_download(gm.ln_akhir_g, cpu.ln_akhir_gamma->nilai);
    param_download(gm.ln_akhir_b, cpu.ln_akhir_beta->nilai);

    param_download(gm.b_out, cpu.b_out->nilai);
    for (size_t i = 0; i < cpu.blocks.size(); ++i) download_block_to_cpu(gm.blocks[i], cpu.blocks[i]);
}

// Nolkan SELURUH state optimizer (akum/v buat AdaGrad & Adam, plus m buat Adam).
// Dipakai di BATAS RONDE growing -- niru train.cpp yang bikin
// `std::vector<AdagradState> adagrad(parameter.size())` BARU tiap ronde, jadi
// state optimizer semua parameter (bukan cuma readout yang direinit) ikut reset.
inline void param_reset_opt(GpuParam& p) {
    CUDA_CHECK(cudaMemset(p.akum, 0, sizeof(gk_r) * p.size));
    CUDA_CHECK(cudaMemset(p.m, 0, sizeof(gk_r) * p.size));
}
inline void param_reset_opt_d(GpuParamD& p) {
    CUDA_CHECK(cudaMemset(p.akum, 0, sizeof(gk_r) * p.size));
    CUDA_CHECK(cudaMemset(p.m, 0, sizeof(gk_r) * p.size));
}
inline void gpu_reset_optimizer_state(GpuModel& m) {
    param_reset_opt_d(m.emb_karakter); param_reset_opt(m.emb_posisi);
    param_reset_opt(m.ln_akhir_g); param_reset_opt(m.ln_akhir_b);
    param_reset_opt(m.b_out);
    for (auto& blk : m.blocks) {
        for (auto& p : blk.Wq) param_reset_opt(p);
        for (auto& p : blk.Wk) param_reset_opt(p);
        for (auto& p : blk.Wv) param_reset_opt(p);
        param_reset_opt(blk.Wo); param_reset_opt(blk.ln1_g); param_reset_opt(blk.ln1_b);
        param_reset_opt(blk.ln2_g); param_reset_opt(blk.ln2_b);
        param_reset_opt(blk.Wff1); param_reset_opt(blk.bff1);
        param_reset_opt(blk.Wff2); param_reset_opt(blk.bff2);
    }
}

// ============================================================================
// STATE OPTIMIZER: kumpulkan / unduh / unggah  -- dipakai resume PER-EPOCH.
//
// KENAPA ADA. Sampai 29 Agt 2026 checkpoint cuma menyimpan BOBOT, sehingga resume
// hanya mungkin di batas RONDE (`ronde_mulai = cfg.n_layer`). Satu ronde di
// produksi berdurasi 5-9 jam, dan dengan n_layer=4 bisa 13 jam -- artinya tidak
// ada titik berhenti aman di dalamnya. Menjalankan laptop nonstop sepanjang itu
// tidak realistis, apalagi kalau eksperimen makin dalam.
//
// Untuk melanjutkan di TENGAH ronde, tiga hal harus ikut tersimpan: momentum
// Adam (m), second moment (akum), dan posisi langkah untuk jadwal lr. Yang dua
// pertama ada di GPU dan diurus di sini.
//
// URUTANNYA HARUS TETAP dan sama antara simpan & muat -- disamakan dengan
// gpu_reset_optimizer_state() di atas supaya mudah diperiksa berdampingan.
struct SlotOpt { gk_r* m; gk_r* akum; int size; };   // berkas state tetap double (gk_unggah/gk_unduh)

inline std::vector<SlotOpt> gpu_slot_optimizer(GpuModel& mdl) {
    std::vector<SlotOpt> s;
    auto tambah  = [&](GpuParam& p)  { s.push_back({p.m, p.akum, p.size}); };
    auto tambahD = [&](GpuParamD& p) { s.push_back({p.m, p.akum, p.size}); };
    tambahD(mdl.emb_karakter); tambah(mdl.emb_posisi);
    tambah(mdl.ln_akhir_g); tambah(mdl.ln_akhir_b); tambah(mdl.b_out);
    for (auto& blk : mdl.blocks) {
        for (auto& p : blk.Wq) tambah(p);
        for (auto& p : blk.Wk) tambah(p);
        for (auto& p : blk.Wv) tambah(p);
        tambah(blk.Wo); tambah(blk.ln1_g); tambah(blk.ln1_b);
        tambah(blk.ln2_g); tambah(blk.ln2_b);
        tambah(blk.Wff1); tambah(blk.bff1);
        tambah(blk.Wff2); tambah(blk.bff2);
    }
    return s;
}

inline long long gpu_ukuran_state_optimizer(GpuModel& mdl) {
    long long n = 0;
    for (auto& s : gpu_slot_optimizer(mdl)) n += 2LL * s.size;
    return n * static_cast<long long>(sizeof(double));
}

inline void gpu_unduh_state_optimizer(GpuModel& mdl, std::vector<double>& keluar) {
    auto slot = gpu_slot_optimizer(mdl);
    size_t total = 0;
    for (auto& s : slot) total += 2u * static_cast<size_t>(s.size);
    keluar.resize(total);
    size_t off = 0;
    for (auto& s : slot) {
        gk_unduh(keluar.data() + off, s.m, s.size); off += s.size;
        gk_unduh(keluar.data() + off, s.akum, s.size); off += s.size;
    }
}

inline bool gpu_unggah_state_optimizer(GpuModel& mdl, const std::vector<double>& masuk) {
    auto slot = gpu_slot_optimizer(mdl);
    size_t total = 0;
    for (auto& s : slot) total += 2u * static_cast<size_t>(s.size);
    if (masuk.size() != total) return false;   // jumlah parameter beda -> tolak, jangan diam-diam salah
    size_t off = 0;
    for (auto& s : slot) {
        gk_unggah(s.m, masuk.data() + off, s.size); off += s.size;
        gk_unggah(s.akum, masuk.data() + off, s.size); off += s.size;
    }
    return true;
}

inline void gpu_backward(GpuModel& m, bool nolkan_grad_dulu = true) {
    // Memakai n_aktif urutan dari gpu_forward_batch terakhir.
    int panjang = m.n_aktif * m.seq_len, d_model = m.d_model;
    if (nolkan_grad_dulu) gpu_zero_all_grad(m);
    // Gradient AKTIVASI (bukan parameter) WAJIB dinolkan TIAP chunk, gak peduli
    // gradient accumulation aktif atau enggak -- yang boleh numpuk lintas chunk
    // cuma grad PARAMETER (di gpu_zero_all_grad).
    // logits.grad TIDAK dinolkan: sudah DITIMPA (bukan ditambah) oleh gpu_ce_lebur di forward.
    dbuf_zero_grad(m.X_norm_akhir);
    gpu_zero_d(m.X0.grad, panjang * d_model);
    // dX_last: gradient masuk ke blok TERAKHIR. Ditulis pakai += sama
    // kernel layernorm-backward, jadi WAJIB dinolkan dulu -- kalau enggak,
    // isinya jadi jumlah gradient SEMUA langkah training sebelumnya, dan
    // gradient palsu itu nyebar ke SELURUH block + embedding lewat rantai
    // backward_block (cuma W_out/b_out/ln_akhir yang lolos, karena dihitung
    // SEBELUM titik ini) -- persis pola "loss mentok abis beberapa ratus
    // langkah" yang lama gak ketemu sebabnya.
    gpu_zero_d(m.dX_last, panjang * d_model);

    // dlogits sudah ada di logits.grad (gpu_ce_lebur). Gradien b_out = jumlah kolomnya.
    gpu_jumlah_kolom_tambah(m.logits.grad, m.b_out.grad, panjang, m.vocab_size);
    // Gradien proyeksi keluaran MENAMBAH ke emb_karakter.grad -- jalur kedua weight tying
    gpu_matmul_tied_backward(m.X_norm_akhir.val, m.emb_karakter.val, m.logits.grad,
                              m.X_norm_akhir.grad, m.emb_karakter.grad, m.dx_parsial,
                              panjang, d_model, m.vocab_size);
    gpu_layernorm_backward_dd(m.X_norm_akhir.grad, m.ln_akhir_g.val, m.xhat_akhir, m.invstd_akhir, m.dX_last, m.ln_akhir_g.grad, m.ln_akhir_b.grad, panjang, d_model);

    int n_layer = static_cast<int>(m.blocks.size());
    for (int i = n_layer - 1; i >= 0; --i) {
        const gk_r* X_in = (i == 0) ? m.X0.val : m.blocks[i - 1].X_out;
        const gk_r* dXout = (i == n_layer - 1) ? m.dX_last : m.blocks[i + 1].dX_in;
        backward_block(m.blocks[i], X_in, dXout, m.blocks[i].dX_in, m.mask, m.n_aktif);
    }
    gpu_embed_backward_tied_rows(m.blocks[0].dX_in, m.d_token, m.emb_karakter.grad, m.emb_posisi.grad, panjang, m.seq_len, d_model);
    // A4: emb_posisi (nol) tak dipakai model RoPE -> gradiennya dibuang supaya Adam tak pernah menggerakkannya.
    if (!m.blocks.empty() && m.blocks[0].rope) CUDA_CHECK(cudaMemset(m.emb_posisi.grad, 0, sizeof(float) * m.emb_posisi.size));
}
