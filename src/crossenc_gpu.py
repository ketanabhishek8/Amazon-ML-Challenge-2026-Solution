# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Third cross-encoder, fully fine-tuned on a CUDA GPU (used on an RTX 4060 laptop GPU, ~3.5 h). Self-contained: needs
only torch, transformers, polars/pyarrow, numpy. Same 2 S1-grouped folds as the tree models: the model for fold f is
trained on the band pairs of fold 1-f and scores fold f; test pairs get the average of both fold models.
Inputs are the band exports of crossenc.py (text of both records, label, fold).

  python crossenc_gpu.py --data <work_dir> --train-file ce12_band_train.parquet --test-file ce12_band_test.parquet \
      --out <work_dir> [--model intfloat/multilingual-e5-base] [--epochs 2] [--bs 64] [--max-len 96] [--lr 3e-5]

Writes <out>/ce3_train.parquet and <out>/ce3_test.parquet (x_key, s1_key, ce_logit) and prints a quality check."""
import argparse, math, os, time
import numpy as np, polars as pl, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--train-file", default="band_train.parquet"); ap.add_argument("--test-file", default="band_test.parquet")
ap.add_argument("--model", default="intfloat/multilingual-e5-base")
ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--max-len", type=int, default=96); ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--name", default="ce3", help="output prefix: <name>_train/test.parquet")
ap.add_argument("--score-bs", type=int, default=512); ap.add_argument("--limit", type=int, default=0, help="debug: pairs per fold")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", flush=True)
tok = AutoTokenizer.from_pretrained(a.model)
tr = pl.read_parquet(os.path.join(a.data, a.train_file), columns=["x_key", "s1_key", "p", "label", "fold", "text_a", "text_b"])
te = pl.read_parquet(os.path.join(a.data, a.test_file), columns=["x_key", "s1_key", "text_a", "text_b"])
print(f"train band {tr.height:,} (pos {tr['label'].mean():.3f}) | test band {te.height:,}", flush=True)


def fit(d, seed=0):
    torch.manual_seed(seed)
    m = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=1).to(dev)
    A, B, y = d["text_a"].to_list(), d["text_b"].to_list(), d["label"].cast(pl.Float32).to_numpy()
    steps = a.epochs * math.ceil(len(A) / a.bs)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    lossf = torch.nn.BCEWithLogitsLoss(); rng = np.random.default_rng(seed); m.train(); t0 = time.time(); st = 0
    for ep in range(a.epochs):
        order = rng.permutation(len(A))
        for i in range(0, len(order), a.bs):
            ix = order[i:i + a.bs]
            enc = tok([A[j] for j in ix], [B[j] for j in ix], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt").to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                lg = m(**enc).logits.squeeze(-1)
            loss = lossf(lg.float(), torch.from_numpy(y[ix]).to(dev))
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); opt.zero_grad(set_to_none=True); st += 1
            if st % 500 == 0:
                el = time.time() - t0
                print(f"  epoch {ep} step {st}/{steps} loss {loss.item():.4f} | {st * a.bs / el:.0f} pairs/s | eta {(steps - st) * el / st / 60:.1f} min", flush=True)
    return m


@torch.inference_mode()
def score(m, d):
    m.eval(); A, B = d["text_a"].to_list(), d["text_b"].to_list()
    order = np.argsort([len(s) + len(t) for s, t in zip(A, B)]); out = np.empty(len(A), dtype=np.float32)
    for i in range(0, len(order), a.score_bs):
        ix = order[i:i + a.score_bs]
        enc = tok([A[j] for j in ix], [B[j] for j in ix], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt").to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out[ix] = m(**enc).logits.squeeze(-1).float().cpu().numpy()
    return out


oof, tests = [], []
for f in (0, 1):
    d = tr.filter(pl.col("fold") == 1 - f)
    if a.limit: d = d.sample(min(a.limit, d.height), seed=1)
    print(f"fold {f}: training on {d.height:,} pairs of fold {1 - f}", flush=True)
    m = fit(d, a.seed)
    sc = tr.filter(pl.col("fold") == f)
    oof.append(sc.select("x_key", "s1_key", "p", "label").with_columns(pl.Series("ce_logit", score(m, sc))))
    tests.append(te.select("x_key", "s1_key").with_columns(pl.Series("ce_logit", score(m, te))))
    del m; torch.cuda.empty_cache()
o = pl.concat(oof)
o.select("x_key", "s1_key", "ce_logit").write_parquet(os.path.join(a.out, f"{a.name}_train.parquet"))
pl.concat(tests).group_by("x_key", "s1_key").agg(pl.col("ce_logit").mean()).write_parquet(os.path.join(a.out, f"{a.name}_test.parquet"))
y = o["label"].cast(pl.Float64).to_numpy(); p = np.clip(o["p"].cast(pl.Float64).to_numpy(), 1e-6, 1 - 1e-6)
ll = lambda q: float(-np.mean(y * np.log(np.clip(q, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(np.clip(1 - q, 1e-6, 1 - 1e-6))))
ce = o["ce_logit"].to_numpy()
print(f"QUALITY CHECK on {len(y):,} band pairs (log-loss): GBDT {ll(p):.4f} | this CE alone {ll(1 / (1 + np.exp(-ce))):.4f} "
      f"(Mac 6-layer 0.3828, 12-layer 0.3295)", flush=True)
print("wrote", os.path.join(a.out, f"{a.name}_train.parquet"), "and", f"{a.name}_test.parquet")
