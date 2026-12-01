"""JURI GENERATOR di Colab (22 Nov 2026) -- validasi Sahabat-AI 9B sebagai pemberi label L/P/K/G/R (rubrik klasifikasi v2).
Ditanam ke notebook oleh colab/buat_notebook_juri.py. Satu proses, vLLM, greedy (suhu 0).

    python juri_colab.py --model <hf_id> --butir /content/butir_juri.json --keluar <folder Drive> --nama juri_val

Keluaran: <nama>_label.tsv (id, label, teks mentah keluaran), <nama>_stat.json. Aman bila terputus: id yang sudah ada dilewati.
SEMUA eksekusi di main() (vLLM spawn mengimpor ulang skrip; lihat catatan gen_colab.py).
"""
import argparse
import json
import os
import re
import time

RUBRIK = """Kamu adalah juri penilai balasan obrolan berbahasa Indonesia.
Pesan adalah kalimat pembuka obrolan santai sehari-hari dari seseorang; balasan adalah tanggapan lawan bicaranya.
Beri SATU label untuk balasan, menurut alasan UTAMA:
- L = LAYAK: masuk akal sebagai tanggapan atas pesan INI, MENANGGAPI INTI pesan, dan wajar diucapkan orang sungguhan. Utamakan MAKNA: 1-2 kata yang janggal tapi artinya masuk akal tetap L. Balasan pendek yang alami dan tepat juga L.
- P = SALAH TANGKAP: balasan salah paham isi pesan, bertentangan dengan pesan, tidak menjawab pertanyaannya, melenceng dari topik, ATAU tidak menanggapi inti pesan (meremehkan, mengambang, atau hanya menyinggung pinggirannya; misalnya orang mengeluh sudah belajar sampai larut tapi susah paham dibalas "mungkin kamu kurang latihan") -- padahal untuk membalas dengan benar tidak diperlukan pengetahuan khusus.
- K = PENGETAHUAN: balasan gagal karena pengetahuan dunia nyata yang salah atau tidak ada -- fakta, harga/angka yang tak masuk akal, tempat, cara kerja sesuatu, kebiasaan/aturan sehari-hari, sebab-akibat. TERMASUK "SOK TAHU": memberi informasi spesifik yang tidak mungkin diketahui si pembalas, walaupun terdengar wajar -- misalnya ditanya arah ke restoran tertentu lalu langsung menjawab "lurus terus sampai perempatan", atau ditanya harga barang yang tidak jelas lalu menyebut "sekitar Rp 150 ribu".
- G = GENERIK: reaksi umum yang cocok untuk pesan apa pun ("Wah, keren banget!", "Serius? Kenapa?", "Iya, aku juga sering gitu", "Wah, gimana caranya?") tanpa menanggapi isi pesan.
- R = RUSAK: kalimat tak gramatikal parah, berulang-ulang, terpotong, atau tak terbaca sehingga maknanya hilang.
Bila ada lebih dari satu masalah, pilih yang paling menentukan kegagalannya. Bersikaplah ketat: L hanya bila balasan benar-benar menanggapi inti pesan dengan masuk akal.

Pesan: {pesan}
Balasan: {balasan}

Jawab tepat dalam dua baris:
Alasan: <satu kalimat singkat>
Label: <satu huruf L, P, K, G, atau R>"""

# C2 (22 Nov): varian "inti dulu" -- generator menulis inti pesan dulu, lalu menilai apakah balasan menanggapinya.
RUBRIK_INTI = RUBRIK.replace("""Jawab tepat dalam dua baris:
Alasan: <satu kalimat singkat>
Label: <satu huruf L, P, K, G, atau R>""", """Kerjakan berurutan dan jawab tepat dalam tiga baris:
Inti pesan: <apa yang sebenarnya dimaksud/diminta/dirasakan pengirim, satu kalimat>
Menanggapi inti?: <ya/tidak, lalu alasan singkat; ingat: info spesifik yang tak mungkin diketahui = sok tahu>
Label: <satu huruf L, P, K, G, atau R>""")
CONTOH_KEPALA = "Contoh penilaian yang benar (dari juri manusia):\n"


POLA = re.compile(r"Label\s*:\s*\**\s*([LPKGR])\b", re.I)


def urai(teks):
    m = POLA.search(teks)
    if m:
        return m.group(1).upper()
    m = re.findall(r"\b([LPKGR])\b", teks)
    return m[-1].upper() if m else "?"


def peluang_L(keluaran):
    """P(label = L) di posisi token label TERAKHIR (huruf L/P/K/G/R) -- dari logprob top-10, dinormalkan atas 5 huruf.
    -1 bila posisi label tak ditemukan."""
    import math
    lp = keluaran.logprobs or []
    for pos in range(len(keluaran.token_ids) - 1, -1, -1):
        d = lp[pos] if pos < len(lp) else None
        if not d:
            continue
        pilih = d.get(keluaran.token_ids[pos])
        if pilih is not None and (pilih.decoded_token or "").strip().upper() in ("L", "P", "K", "G", "R"):
            m = {}
            for x in d.values():
                h = (x.decoded_token or "").strip().upper()
                if h in ("L", "P", "K", "G", "R"):
                    m[h] = m.get(h, 0.0) + math.exp(x.logprob)
            tot = sum(m.values())
            return m.get("L", 0.0) / tot if tot > 0 else -1.0
    return -1.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--butir", required=True)
    p.add_argument("--keluar", required=True)
    p.add_argument("--nama", default="juri_val")
    p.add_argument("--kv-fp8", type=int, default=1)
    p.add_argument("--mem", type=float, default=0.92)
    p.add_argument("--varian", default="v2", choices=["v2", "inti", "inti_fs"])
    p.add_argument("--contoh", default="")   # JSON [{pesan, balasan, label}] untuk inti_fs
    a = p.parse_args()
    os.makedirs(a.keluar, exist_ok=True)
    import torch
    from vllm import LLM, SamplingParams
    fp8 = torch.cuda.get_device_capability() >= (8, 9)
    opsi = dict(model=a.model, dtype="bfloat16", quantization="fp8" if fp8 else None, max_model_len=4096,
                gpu_memory_utilization=a.mem, seed=1)
    if a.kv_fp8:
        opsi["kv_cache_dtype"] = "fp8"
    print("GPU:", torch.cuda.get_device_name(), "| opsi:", {k: v for k, v in opsi.items() if k != "model"}, flush=True)
    llm = LLM(**opsi)
    butir = json.load(open(a.butir, encoding="utf-8"))
    f_lab = os.path.join(a.keluar, a.nama + "_label.tsv")
    sudah = set()
    if os.path.exists(f_lab):
        sudah = {l.split("\t")[0] for l in open(f_lab, encoding="utf-8") if l.strip()}
    sisa = [b for b in butir if str(b["id"]) not in sudah]
    print("butir %d, sudah %d, sisa %d" % (len(butir), len(sudah), len(sisa)), flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=200, logprobs=10)
    tmpl = RUBRIK if a.varian == "v2" else RUBRIK_INTI
    if a.varian == "inti_fs":
        cs = json.load(open(a.contoh, encoding="utf-8"))
        blok = CONTOH_KEPALA + "\n".join("- Pesan: %s | Balasan: %s | Label: %s" % (c["pesan"], c["balasan"], c["label"])
                                         for c in cs)
        blok = blok.replace("{", "{{").replace("}", "}}")   # tmpl masih akan di-.format()
        tmpl = tmpl.replace("Pesan: {pesan}", blok + "\n\nSekarang nilai yang ini.\nPesan: {pesan}")
    t0, tok = time.time(), 0
    for s in range(0, len(sisa), 512):
        potong = sisa[s:s + 512]
        pr = [[{"role": "user", "content": tmpl.format(pesan=b["pesan"], balasan=b["balasan"])}] for b in potong]
        out = llm.chat(pr, sp, use_tqdm=True)
        with open(f_lab, "a", encoding="utf-8") as f:
            for b, o in zip(potong, out):
                t = o.outputs[0].text
                tok += len(o.outputs[0].token_ids)
                f.write("%s\t%s\t%.4f\t%s\n" % (b["id"], urai(t), peluang_L(o.outputs[0]),
                                                 t.replace("\t", " ").replace("\n", " | ")))
    stat = {"model": a.model, "butir": len(butir), "token_keluar": tok, "detik": round(time.time() - t0, 1)}
    json.dump(stat, open(os.path.join(a.keluar, a.nama + "_stat.json"), "w"), indent=1)
    print(stat, flush=True)


if __name__ == "__main__":
    main()
