// TABEL MATMUL PAKET 4 (calon) -- DITULIS OLEH ALAT engine_gpu/sapu_mm.cu, jangan disunting tangan.
// Dipakai hanya bila dibangun dgn -DGK_MM_TABEL. Isi awal: kosong (semua bentuk memakai heuristik).
#pragma once
struct GkTabelMM { int m, n, K, batch; signed char ta, tb, seg, k, S; };
// ta = operand A ber-stride 1 di sumbu K (pola "A"), tb = operand B ber-stride 1 di sumbu N (pola "B"), seg = K bersegmen.
static const GkTabelMM GK_TABEL_MM[] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0}   // penutup
};
inline bool gk_tabel_cari(int m, int n, int K, int batch, bool ta, bool tb, bool seg, int& k, int& S) {
    for (const auto& e : GK_TABEL_MM) {
        if (e.m == 0) break;
        if (e.m == m && e.n == n && e.K == K && e.batch == batch && e.ta == ta && e.tb == tb && e.seg == seg) {
            k = e.k; S = e.S; return true;
        }
    }
    return false;
}
