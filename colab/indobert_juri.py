"""JURI INDOBERT di Colab (26 Nov 2026) -- classifier biner L / bukan-L, dilatih dari label juri A Opus.
Pra-registrasi: HASIL_EKSPERIMEN.md "VALIDASI JURI INDOBERT" & data_prep/siapkan_indobert.py.

    python indobert_juri.py --model indobenchmark/indobert-base-p1 --data /content/ib --keluar <folder> --nama ib_base

Pelatihan: masukan "pesan [SEP] balasan" (maks 128 token), AdamW lr 2e-5 wd 0,01, warmup linier 10%, batch 32, 3 epoch,
seed 1601. Epoch dipilih dgn loss DEV terendah (dev = pesan terpisah). Ambang uji P(L) >= 0,5 TETAP (tak disetel).
Keluaran: <nama>_label.tsv (id, label L/P, P(L)) utk 364 butir uji, <nama>_stat.json (metrik dev per epoch).
"""
import argparse
import json
import os
import random
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--keluar", required=True)
    p.add_argument("--nama", required=True)
    p.add_argument("--epoch", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--maks", type=int, default=128)
    a = p.parse_args()
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    random.seed(1601); np.random.seed(1601); torch.manual_seed(1601)
    dev_ = "cuda"
    baca = lambda f: [json.loads(l) for l in open(os.path.join(a.data, f), encoding="utf-8") if l.strip()]
    lat, dv = baca("latih.jsonl"), baca("dev.jsonl")
    uji = json.load(open(os.path.join(a.data, "uji.json"), encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2).to(dev_)

    def enc(rows):
        e = tok([r["pesan"] for r in rows], [r["balasan"] for r in rows], truncation=True, max_length=a.maks,
                padding=True, return_tensors="pt")
        return {k: v.to(dev_) for k, v in e.items()}

    def prob_L(rows):
        model.eval(); out = []
        with torch.no_grad():
            for s in range(0, len(rows), 128):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**enc(rows[s:s + 128])).logits.float()
                out += torch.softmax(lg, -1)[:, 1].tolist()
        return out

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    langkah = a.epoch * ((len(lat) + a.bs - 1) // a.bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * langkah), langkah)
    stat, terbaik, simpan = {"model": a.model, "latih": len(lat), "dev": len(dv), "epoch": []}, 1e9, None
    t0 = time.time()
    for ep in range(1, a.epoch + 1):
        model.train(); random.shuffle(lat)
        for s in range(0, len(lat), a.bs):
            b = lat[s:s + a.bs]
            y = torch.tensor([r["label"] for r in b], device=dev_)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.cross_entropy(model(**enc(b)).logits.float(), y)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        pd = prob_L(dv)
        y = np.array([r["label"] for r in dv]); q = np.clip(np.array(pd), 1e-6, 1 - 1e-6)
        dloss = float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
        pred = q >= 0.5
        acc = float(np.mean(pred == y)); presL = float(np.mean(y[pred])) if pred.any() else 0.0
        stat["epoch"].append({"ep": ep, "dev_loss": round(dloss, 4), "dev_akurasi": round(acc, 4), "dev_presisi_L": round(presL, 4),
                              "dev_porsi_L": round(float(pred.mean()), 4)})
        print(stat["epoch"][-1], flush=True)
        if dloss < terbaik:
            terbaik = dloss
            simpan = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(simpan)
    pu = prob_L(uji)
    with open(os.path.join(a.keluar, a.nama + "_label.tsv"), "w", encoding="utf-8") as f:
        for r, q in zip(uji, pu):
            f.write("%d\t%s\t%.4f\n" % (r["id"], "L" if q >= 0.5 else "P", q))
    stat["detik"] = round(time.time() - t0, 1)
    stat["uji_porsi_L"] = round(float(np.mean(np.array(pu) >= 0.5)), 4)
    json.dump(stat, open(os.path.join(a.keluar, a.nama + "_stat.json"), "w"), indent=1)
    print(stat, flush=True)


if __name__ == "__main__":
    main()
