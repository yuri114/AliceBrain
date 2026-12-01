"""JURI MODEL TERBUKA BESAR di Colab (23 Nov 2026) -- calon pengganti juri A (Opus). RUBRIK & urai IDENTIK juri_colab_v1
(konfigurasi C tervalidasi); beda hanya model, kuantisasi otomatis per GPU, opsi --no-think (Qwen3).
Disalin dari: juri_colab_v1_SEBELUM_c2.py (22 Nov) --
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

POLA = re.compile(r"Label\s*:\s*\**\s*([LPKGR])\b", re.I)


def urai(teks):
    m = POLA.search(teks)
    if m:
        return m.group(1).upper()
    m = re.findall(r"\b([LPKGR])\b", teks)
    return m[-1].upper() if m else "?"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--butir", required=True)
    p.add_argument("--keluar", required=True)
    p.add_argument("--nama", required=True)
    p.add_argument("--kuant", default="auto", choices=["auto", "fp8", "none"])
    p.add_argument("--kv-fp8", type=int, default=0)
    p.add_argument("--mem", type=float, default=0.92)
    p.add_argument("--len", type=int, default=2048)
    p.add_argument("--no-think", type=int, default=0)   # Qwen3: matikan mode berpikir (template chat)
    a = p.parse_args()
    os.makedirs(a.keluar, exist_ok=True)
    import torch
    from vllm import LLM, SamplingParams
    cap = torch.cuda.get_device_capability()
    kuant = ("fp8" if cap >= (8, 9) else None) if a.kuant == "auto" else (None if a.kuant == "none" else "fp8")
    opsi = dict(model=a.model, dtype="bfloat16", quantization=kuant, max_model_len=a.len, gpu_memory_utilization=a.mem, seed=1)
    if a.kv_fp8:
        opsi["kv_cache_dtype"] = "fp8"
    if "gemma-3" in a.model:
        opsi["limit_mm_per_prompt"] = {"image": 0}
    print("GPU:", torch.cuda.get_device_name(), "| opsi:", {k: v for k, v in opsi.items() if k != "model"}, flush=True)
    llm = LLM(**opsi)
    butir = json.load(open(a.butir, encoding="utf-8"))
    f_lab = os.path.join(a.keluar, a.nama + "_label.tsv")
    sudah = set()
    if os.path.exists(f_lab):
        sudah = {l.split("\t")[0] for l in open(f_lab, encoding="utf-8") if l.strip()}
    sisa = [b for b in butir if str(b["id"]) not in sudah]
    print("butir %d, sudah %d, sisa %d" % (len(butir), len(sudah), len(sisa)), flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=120)
    kw = {"chat_template_kwargs": {"enable_thinking": False}} if a.no_think else {}
    t0, tok = time.time(), 0
    for s in range(0, len(sisa), 256):
        potong = sisa[s:s + 256]
        pr = [[{"role": "user", "content": RUBRIK.format(pesan=b["pesan"], balasan=b["balasan"])}] for b in potong]
        out = llm.chat(pr, sp, use_tqdm=True, **kw)
        with open(f_lab, "a", encoding="utf-8") as f:
            for b, o in zip(potong, out):
                t = o.outputs[0].text
                tok += len(o.outputs[0].token_ids)
                f.write("%s\t%s\t%s\n" % (b["id"], urai(t), t.replace("\t", " ").replace("\n", " | ")))
    lab = [l.split("\t")[1] for l in open(f_lab, encoding="utf-8") if l.strip()]
    stat = {"model": a.model, "butir": len(butir), "token_keluar": tok, "detik": round(time.time() - t0, 1),
            "label": {x: lab.count(x) for x in sorted(set(lab))}}
    json.dump(stat, open(os.path.join(a.keluar, a.nama + "_stat.json"), "w"), indent=1)
    print(stat, flush=True)


if __name__ == "__main__":
    main()
