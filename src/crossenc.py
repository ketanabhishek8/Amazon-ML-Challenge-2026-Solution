# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Cross-encoder re-ranker for the uncertain band (layer B).

A small multilingual transformer (intfloat/multilingual-e5-small, MIT licence, 118M parameters) reads the raw
S1 record and the S2/S3 record side by side and scores the pair. It is fine-tuned only on pairs the stage-1
model is unsure about (LO < p < HI) and its logit becomes a stage-2 feature. Out-of-fold like the LightGBM
models: the model for fold f is trained on the band pairs of fold 1-f (same S1-grouped folds) and scores
fold f; test scores are the average of both models.

  python crossenc.py export --split train|test
  python crossenc.py gate                     # quick check: does CE + GBDT beat GBDT on band log-loss?
  python crossenc.py train --fold 0|1
  python crossenc.py score --split train|test
"""
import argparse
import math
import os
import time

import numpy as np
import polars as pl

from blocking import id_key
from featurize import fold_expr, train_labels
from io_utils import vpath, work_dir

MODEL = os.environ.get("ER_CE_MODEL", "intfloat/multilingual-e5-small")
LO, HI = float(os.environ.get("ER_CE_LO", "0.02")), float(os.environ.get("ER_CE_HI", "0.98"))
MAX_LEN = 64      # pair length p50 42 / p90 66 tokens; truncation trims address tails first
TRAIN_BS, SCORE_BS = 64, 512
# Speed on a laptop GPU (Apple MPS): keep the first N_LAYERS of the 12 transformer layers and freeze the 250k x 384
# word-embedding table (96M of the 118M parameters); 333 vs 96 training pairs/s, 1,610 vs 366 scoring pairs/s.
N_LAYERS = int(os.environ.get("ER_CE_LAYERS", "6"))
NAME = os.environ.get("ER_CE_NAME", "ce")  # artefact prefix, so several cross-encoders can coexist (ce, ce12, ...)
# Test pairs of countries without labelled training data can be skipped: their final predictions come from the
# stage 2 without the cross-encoder (predict.py --unseen-from). Found from the data, never a fixed list.
SEEN_ONLY = bool(os.environ.get("ER_CE_SEEN_ONLY"))
LR, WARMUP = 3e-5, 0.05


def _raw(split: str) -> pl.DataFrame:
    """key -> 'name | address' text for every record of the split (raw strings: casing, typos, legal forms)."""
    return pl.concat([
        pl.read_parquet(work_dir() / "raw" / f"{split}_source{i}.parquet", columns=["entity_id", "business_name", "business_address"])
        for i in (1, 2, 3)
    ]).select(id_key("entity_id").alias("key"),
              (pl.col("business_name").fill_null("") + " | " + pl.col("business_address").fill_null("")).alias("text"))


def export(split: str) -> None:
    src = "oof.parquet" if split == "train" else "test_pred_stage1.parquet"
    cols = ["x_key", "s1_key", "p"] + (["label"] if split == "train" else [])
    d = pl.read_parquet(vpath(src), columns=cols).filter((pl.col("p") > LO) & (pl.col("p") < HI))
    if SEEN_ONLY and split == "test":
        seen = pl.read_parquet(work_dir() / "raw" / "train_source1.parquet", columns=["country"])["country"].unique()
        s1c = pl.read_parquet(work_dir() / "raw" / "test_source1.parquet", columns=["entity_id", "country"])
        keep = s1c.filter(pl.col("country").is_in(seen.implode())).select(id_key("entity_id").alias("s1_key"))
        d = d.join(keep, on="s1_key")
    raw = _raw(split)
    d = (d.join(raw.rename({"key": "s1_key", "text": "text_a"}), on="s1_key")
          .join(raw.rename({"key": "x_key", "text": "text_b"}), on="x_key"))
    if split == "train":
        d = d.join(train_labels(), on="x_key", how="left").with_columns(fold_expr()).drop("true_s1")
    d.write_parquet(vpath(f"{NAME}_band_{split}.parquet"))
    print(f"{split}: {d.height:,} band pairs ({LO} < p < {HI})" + (f", positives {d['label'].mean():.3f}" if split == "train" else ""))


def _device():
    import torch
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def _fit(d: pl.DataFrame, out_dir, epochs: int = 1, seed: int = 0):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    torch.manual_seed(seed)
    dev = _device()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1)
    base = model.base_model
    base.encoder.layer = base.encoder.layer[:N_LAYERS]
    model.config.num_hidden_layers = N_LAYERS
    base.embeddings.word_embeddings.weight.requires_grad_(False)
    model.to(dev)
    a, b, y = d["text_a"].to_list(), d["text_b"].to_list(), d["label"].cast(pl.Float32).to_numpy()
    steps = epochs * math.ceil(len(a) / TRAIN_BS)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=LR, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    lossf = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    model.train()
    t0, step = time.time(), 0
    for ep in range(epochs):
        order = rng.permutation(len(a))
        for i in range(0, len(order), TRAIN_BS):
            idx = order[i:i + TRAIN_BS]
            enc = tok([a[j] for j in idx], [b[j] for j in idx], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(dev)
            logit = model(**enc).logits.squeeze(-1)
            loss = lossf(logit, torch.from_numpy(y[idx]).to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 200 == 0:
                el = time.time() - t0
                print(f"epoch {ep} step {step}/{steps} loss {loss.item():.4f} | {step * TRAIN_BS / el:.0f} pairs/s, "
                      f"eta {(steps - step) * el / step / 60:.1f} min", flush=True)
    if out_dir is not None:
        model.save_pretrained(str(out_dir)); tok.save_pretrained(str(out_dir))
    return model, tok


def _score(model, tok, d: pl.DataFrame) -> np.ndarray:
    import torch
    dev = _device()
    model.eval()
    a, b = d["text_a"].to_list(), d["text_b"].to_list()
    order = np.argsort([len(s) + len(t) for s, t in zip(a, b)])  # length-sorted batches pad less
    out = np.empty(len(a), dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "mps"):
        for n, i in enumerate(range(0, len(order), SCORE_BS)):
            idx = order[i:i + SCORE_BS]
            enc = tok([a[j] for j in idx], [b[j] for j in idx], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(dev)
            out[idx] = model(**enc).logits.squeeze(-1).float().cpu().numpy()
            if n % 200 == 0:
                print(f"scored {i + len(idx):,}/{len(a):,} ({(i + len(idx)) / (time.time() - t0):.0f} pairs/s)", flush=True)
    return out


def _logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def gate(n_train: int = 100_000, n_eval: int = 50_000) -> None:
    """Abort gate: a CE trained on n_train fold-1 band pairs, scored on n_eval fold-0 band pairs. Reports band
    log-loss of the GBDT, the CE and a 2-feature logistic blend fitted with 2-fold CV on the eval pairs."""
    from sklearn.linear_model import LogisticRegression
    d = pl.read_parquet(vpath(f"{NAME}_band_train.parquet"))
    tr = d.filter(pl.col("fold") == 1).sample(min(n_train, d.height), seed=1)
    ev = d.filter(pl.col("fold") == 0).sample(n_eval, seed=2)
    model, tok = _fit(tr, None)
    ce = _score(model, tok, ev)
    y, p = ev["label"].cast(pl.Float64).to_numpy(), ev["p"].cast(pl.Float64).to_numpy()
    lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    X = np.c_[lg, ce]
    half = np.arange(len(y)) % 2 == 0
    bl = np.empty(len(y))
    for m in (half, ~half):
        bl[m] = LogisticRegression().fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    g, c, b = _logloss(y, p), _logloss(y, 1 / (1 + np.exp(-ce))), _logloss(y, bl)
    print(f"band log-loss on {len(y):,} fold-0 pairs: GBDT {g:.4f} | CE {c:.4f} | blend {b:.4f} "
          f"({(g - b) / g * 100:+.1f}% vs GBDT; gate needs >= 5%)", flush=True)
    if (g - b) / g < 0.05:
        raise SystemExit(3)


def train(fold: int) -> None:
    d = pl.read_parquet(vpath(f"{NAME}_band_train.parquet")).filter(pl.col("fold") == 1 - fold)
    print(f"CE fold {fold}: training on {d.height:,} band pairs of fold {1 - fold}", flush=True)
    _fit(d, vpath(f"{NAME}_fold{fold}"))


def score(split: str) -> None:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    d = pl.read_parquet(vpath(f"{NAME}_band_{split}.parquet"))
    parts = []
    for f in (0, 1):
        path = str(vpath(f"{NAME}_fold{f}"))
        model = AutoModelForSequenceClassification.from_pretrained(path).to(_device())
        tok = AutoTokenizer.from_pretrained(path)
        sub = d.filter(pl.col("fold") == f) if split == "train" else d
        parts.append(sub.select("x_key", "s1_key").with_columns(pl.Series("ce_logit", _score(model, tok, sub))))
        del model
    out = pl.concat(parts)
    if split == "test":  # average of both fold models
        out = out.group_by("x_key", "s1_key").agg(pl.col("ce_logit").mean())
    out.write_parquet(vpath(f"{NAME}_{split}.parquet"))
    print(f"CE scores {split}: {out.height:,} pairs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "gate", "train", "score"])
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--fold", type=int, choices=[0, 1], default=0)
    a = ap.parse_args()
    {"export": lambda: export(a.split), "gate": gate, "train": lambda: train(a.fold),
     "score": lambda: score(a.split)}[a.cmd]()
