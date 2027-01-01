#!/bin/bash
# LINTASAN UJI ALGORITMA (26 Des 2026). Rancangan: RENCANA_PERBAIKAN.md "Rancangan lintasan uji algoritma"; aturan putusan:
# HASIL_EKSPERIMEN.md "PRA-REGISTRASI LINTASAN UJI ALGORITMA". Ringkasan hasil: python ringkas_lintasan_uji.py
#
# Run proksi = resep produksi L4 dipadatkan ke 1 EPOCH (cosine penuh dalam 1 epoch), ~40 mnt di charger 220 W.
# Tahap:
#   a0_d356      baseline d356 LR 0,0012 seed 1337/1338/1339 (derau -> AMBANG), lalu cek LR 0,0008 & 0,0018 (seed 1337)
#   a0_d232_lr   d232 (L4 d232 ff928) cek LR 0,0012 & 0,0024 (seed 1337)
#   a0_d232 <lr> d232 seed 1338/1339 pada LR terpilih (mis. 0.0024); seed 1337-nya diambil dari a0_d232_lr
#   a1           A1 d_head 89->88: kandidat d352 ff1408 lawan baseline d356 di fraksi 0,953 (waktu setara), seed 1337/1338
#   a2           A2 RMSNorm: d356 norma=rms lawan baseline A0 (r = 1,000), seed 1337/1338; exe build_uji/lu2
#   a3           A3 SwiGLU: d356 ffn=swiglu F 948 (param setara ff1424) lawan baseline A0 (r = 1,004), seed 1337/1338; exe build_uji/lu3
#   a4           A4 RoPE: d356 posisi=rope (emb_posisi nol & beku) lawan baseline A0 (r = 1,007), seed 1337/1338; exe build_uji/lu4
#   a5           A5 Muon: d356 opt=muon di fraksi 0,683 (r = 1,465 -> waktu GPU setara) lawan baseline A0, seed 1337/1338; lalu
#                1 run INFO token-setara (opt=muon penuh, s1337, bukan putusan); exe build_uji/lu5
#   a5b          A5b Muon dgn kernel NS teroptimasi (1 Jan 2027, algoritma sama): fraksi 0,803 (r = 1,245) lawan baseline A0,
#                seed 1337/1338; exe build_uji/lu5b
#   a5b_d232     cek skala A5b (MENANG di d356): d232 opt=muon fraksi 0,852 (r d232 = 1,174) lawan baseline d232 lr0012,
#                seed 1337/1338; exe build_uji/lu5b
#
# PAKAI (sesudah commit, supaya cap versi bersih):  bash build_gpu.sh build_uji/lu && bash jalankan_lintasan_uji.sh a0_d356
# JEDA: Ctrl+C atau pkill -f "checkpoints/lu_" (aman kapan pun)     LANJUT: jalankan perintah tahap yang sama lagi
# Run yang sudah selesai dilewati; run yang terhenti dilanjutkan dari state terakhirnya (termasuk tengah epoch).
set -u
cd "$(dirname "$0")" || exit 1
TAHAP="${1:-}"
exec 9> .kunci_lintasan_uji
flock -n 9 || { echo "sudah berjalan di proses lain -> batal"; exit 1; }
pgrep -f "train_gpu|latih_sft|latih_dpo" >/dev/null && { echo "GPU dipakai training lain -> batal"; exit 1; }
X=build_uji/lu
# A2 dst. butuh exe yang mengenal flag norma=rms (27 Des 2026). Jalur LayerNorm exe baru IDENTIK BIT dgn exe A0/A1
# (skor_sft_gpu_batch 96.871 skor sama persis), jadi baseline A0 tetap sah sebagai pembanding; exe lama tidak ditimpa.
# A3 butuh exe yang mengenal flag ffn=swiglu (30 Des 2026); jalur ReLU-nya juga identik bit dgn produksi (cek yang sama).
# A4 butuh exe yang mengenal flag posisi=rope (30 Des 2026); jalur embedding-posisinya identik bit dgn produksi (cek yang sama).
# A5 butuh exe yang mengenal flag opt=muon (31 Des 2026); jalur maju identik bit dgn produksi (cek yang sama), jalur Adam
# setara (kernel & potongan sama; uji_muon: parameter non-blok identik bit).
case "$TAHAP" in a2) X=build_uji/lu2 ;; a3) X=build_uji/lu3 ;; a4) X=build_uji/lu4 ;; a5) X=build_uji/lu5 ;; a5b|a5b_d232) X=build_uji/lu5b ;; esac
[ -x $X/train_gpu_cepat.exe ] || { echo "$X/train_gpu_cepat.exe belum ada -> bash build_gpu.sh $X"; exit 1; }
jaga() { systemd-inhibit --what=sleep:idle --who=AliceBrain --why="lintasan uji algoritma" "$@"; }

# run <nama> <seed> <d> <ff> <lr> [flag tambahan...]
run() {
    local nama=$1 seed=$2 d=$3 ff=$4 lr=$5; shift 5
    local log=log_lu_${nama}.txt
    if grep -qsF "=== Selesai ===" "$log"; then echo "lewat (sudah selesai): $nama"; return 0; fi
    echo "== $(date '+%d %b %H:%M') mulai/lanjut: $nama (seed $seed, d$d ff$ff, lr $lr $*)"
    jaga $X/train_gpu_cepat.exe "$seed" "checkpoints/lu_${nama}.bin" adam_cosine 0.01 1 1.0 64 1.0 0 "$d" "$ff" \
        data/pretrain_dialog_colab5.txt data/pretrain_dialog_val.txt 4 1 0.02 "$lr" data/vocab_cerita.bpe 4 - 16 "$@" \
        >> "$log" 2>&1 || { echo "run $nama berhenti (kode $?) -- lihat $log; jalankan lagi utk melanjutkan"; exit 1; }
    grep -qF "=== Selesai ===" "$log" || { echo "run $nama belum selesai -- lihat $log"; exit 1; }
    echo "   selesai: $(grep -a 'loss validasi' "$log" | tail -1)"
}

case "$TAHAP" in
    a0_d356)
        run d356_lr0012_s1337 1337 356 1424 0.0012
        run d356_lr0012_s1338 1338 356 1424 0.0012
        run d356_lr0012_s1339 1339 356 1424 0.0012
        run d356_lr0008_s1337 1337 356 1424 0.0008
        run d356_lr0018_s1337 1337 356 1424 0.0018
        ;;
    a0_d232_lr)
        run d232_lr0012_s1337 1337 232 928 0.0012
        run d232_lr0024_s1337 1337 232 928 0.0024
        ;;
    a0_d232)
        LR="${2:-}"; [ -n "$LR" ] || { echo "pakai: bash jalankan_lintasan_uji.sh a0_d232 <lr, mis. 0.0024>"; exit 1; }
        TAG="lr$(printf '%s' "$LR" | sed 's/^0\.//')"
        run d232_${TAG}_s1338 1338 232 928 "$LR"
        run d232_${TAG}_s1339 1339 232 928 "$LR"
        ;;
    a1)
        # A1 d_head 89 -> 88 (d352 ff1408). bench_langkah 220 W, 9 pasang bergantian (27 Des): r = 0,953 (d352 lebih cepat)
        # -> waktu GPU setara: BASELINE d356 dijalankan di fraksi 0,953, kandidat penuh. Pembanding berpasangan seed 1337/1338.
        run d356_lr0012f0953_s1337 1337 356 1424 0.0012 fraksi=0.953
        run d356_a1d352_s1337      1337 352 1408 0.0012
        run d356_lr0012f0953_s1338 1338 356 1424 0.0012 fraksi=0.953
        run d356_a1d352_s1338      1338 352 1408 0.0012
        ;;
    a2)
        # A2 RMSNorm (ln1, ln2, ln_akhir). bench 220 W 9 pasang (27 Des): r = 1,000 -> waktu setara tanpa fraksi; pembanding
        # = baseline A0 d356_lr0012 seed 1337/1338 (sudah ada).
        run d356_a2rms_s1337 1337 356 1424 0.0012 norma=rms
        run d356_a2rms_s1338 1338 356 1424 0.0012 norma=rms
        ;;
    a3)
        # A3 FFN SwiGLU, F 948 per cabang (W_ff1 d x 2F): param 8.971.832 lawan 8.975.640 (-0,04%). bench 220 W 9 pasang (30 Des):
        # r = 1,004 -> waktu setara tanpa fraksi; pembanding = baseline A0 d356_lr0012 seed 1337/1338 (sudah ada).
        run d356_a3swiglu_s1337 1337 356 948 0.0012 ffn=swiglu
        run d356_a3swiglu_s1338 1338 356 948 0.0012 ffn=swiglu
        ;;
    a4)
        # A4 RoPE di Q/K (n_rot 88 dari d_head 89, basis 10000), emb_posisi nol & beku (param terlatih -22.784, -0,25%).
        # bench 80 W 9 pasang (30 Des): r = 1,007 -> waktu setara tanpa fraksi; pembanding = baseline A0 d356_lr0012 s1337/1338.
        run d356_a4rope_s1337 1337 356 1424 0.0012 posisi=rope
        run d356_a4rope_s1338 1338 356 1424 0.0012 posisi=rope
        ;;
    a5)
        # A5 Muon utk matriks blok (NS5 tensor core FP16, skala Moonlight 0,2 sqrt(max) -> LR 0,0012 & wd 0,01 dipakai ulang),
        # Adam utk sisanya. bench 80 W 9 pasang (31 Des): r = 1,465 (Muon lebih lambat) -> waktu GPU setara: KANDIDAT di
        # fraksi 1/r = 0,683, baseline A0 penuh (sudah ada). Pembanding berpasangan seed 1337/1338.
        run d356_a5muon_s1337 1337 356 1424 0.0012 opt=muon fraksi=0.683
        run d356_a5muon_s1338 1338 356 1424 0.0012 opt=muon fraksi=0.683
        # INFO (bukan putusan): Muon token-setara (epoch penuh, waktu GPU 1,465x) -> seberapa besar untung per token.
        run d356_a5muonpenuh_s1337 1337 356 1424 0.0012 opt=muon
        ;;
    a5b)
        # A5b (1 Jan 2027): Muon SAMA (uji_muon galat 1,33e-3 lawan CPU double; uji kecil di pita run 31 Des), kernel NS
        # teroptimasi. r diukur 6 putaran bergantian x 600 langkah SESI SAMA dgn exe lama: lama 1,493 (31 Des: 1,465),
        # baru 1,245 -> waktu GPU setara: KANDIDAT di fraksi 1/1,245 = 0,803. Baseline A0 penuh s1337/1338, AMBANG 0,010.
        run d356_a5bmuon_s1337 1337 356 1424 0.0012 opt=muon fraksi=0.803
        run d356_a5bmuon_s1338 1338 356 1424 0.0012 opt=muon fraksi=0.803
        ;;
    a5b_d232)
        # Cek skala A5b (1 Jan 2027, sesudah A5b MENANG di d356 -0,0179). r d232 diukur 6 putaran bergantian Adam/Muon x 600
        # langkah, exe lu5b, 80 W: 1,169-1,178 (median 1,174) -> KANDIDAT fraksi 1/1,174 = 0,852. Baseline d232 lr0012 penuh
        # s1337 2,8751 / s1338 2,8754, AMBANG 0,010 (aturan tetap).
        run d232_a5bmuon_s1337 1337 232 928 0.0012 opt=muon fraksi=0.852
        run d232_a5bmuon_s1338 1338 232 928 0.0012 opt=muon fraksi=0.852
        ;;
    *) echo "pakai: bash jalankan_lintasan_uji.sh a0_d356 | a0_d232_lr | a0_d232 <lr> | a1 | a2 | a3 | a4 | a5 | a5b | a5b_d232"; exit 1 ;;
esac
echo "TAHAP $TAHAP SELESAI -> python ringkas_lintasan_uji.py"
