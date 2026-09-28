# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""2-fold (grouped by S1) LightGBM training with out-of-fold predictions, plus the final model.

OOF predictions over *all* train X records let us compute the exact macro F0.5 over every train
S1 entity and tune the decision thresholds.

--stage 1: pair features only (outputs oof.parquet, lgb_fold*.txt, lgb_final.txt)
--stage 2: pair features + stage-2 sibling features built from stage-1 probabilities
           (outputs oof_s2.parquet, lgb_s2_fold*.txt, lgb_s2_final.txt)
"""
import argparse
import glob
import json
import os

import lightgbm as lgb
import numpy as np
import polars as pl

from features import FEATURES, PRIOR_RATE
from io_utils import vpath
from stage2 import S2_FEATURES, S3_FEATURES

PARAMS = dict(
    objective="binary", learning_rate=0.08, num_leaves=127, min_data_in_leaf=200,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    max_bin=255, num_threads=10, verbose=-1, seed=7,
)
PARAMS.update(json.loads(os.environ.get("ER_PARAMS", "{}")))  # e.g. ER_PARAMS='{"learning_rate":0.05}'
TAG = os.environ.get("ER_TAG", "")  # suffix for experiment artefacts, e.g. "_x04" -> oof_x04.parquet
# Vocabulary dropout: the supervised word match rates only exist for words seen in training (US/India).
# Hiding them (-> prior) for a random share of training records forces the model to also rely on the
# label-free word statistics, which is the situation for any unseen country/language (France).
VOCAB_DROPOUT = float(os.environ.get("ER_VOCAB_DROPOUT", "0"))
VOCAB_COLS = ["extra_rate_min", "extra_rate_mean"]


def mask_vocab(d: pl.DataFrame, frac: float = 1.0, seed: int = 123) -> pl.DataFrame:
    """Replace the supervised word-rate features by the prior on a hash-selected share of records."""
    if frac <= 0:
        return d
    sel = (pl.col("x_key").hash(seed=seed) % 1000) < int(frac * 1000)
    return d.with_columns([pl.when(sel & pl.col(c).is_not_null()).then(PRIOR_RATE).otherwise(pl.col(c)).alias(c)
                           for c in VOCAB_COLS if c in d.columns])


def feature_list(stage: int):
    return FEATURES + (S2_FEATURES if stage >= 2 else []) + (S3_FEATURES if stage >= 3 else [])


def artefact(name: str, stage: int):
    """oof.parquet / lgb_fold0.txt ... for stage 1; oof_s2.parquet / lgb_s2_fold0.txt ... for stage 2.
    ER_TAG appends an experiment suffix (oof_x04.parquet, oof_s2_x04.parquet, lgb_s2_fold0_x04.txt)."""
    stem, _, ext = name.partition(".")
    if stage >= 2:
        stem = f"lgb_s{stage}_{stem[4:]}" if stem.startswith("lgb_") else f"{stem}_s{stage}"
    return vpath(f"{stem}{TAG}.{ext}")


def feat_files(split: str):
    return sorted(glob.glob(str(vpath("feat") / f"{split}_*.parquet")))


def _join_s2(d: pl.DataFrame, split: str, sample_filter=None, stage: int = 2) -> pl.DataFrame:
    """Attach stage-2 (and for stage 3 also stage-3) features. `sample_filter` (the same hash predicate
    used to sample `d`) keeps the scan from materialising the whole table; otherwise the x_key range of
    `d` bounds it."""
    for kind in ["s2feat"] + (["s3feat"] if stage >= 3 else []):
        lf = pl.scan_parquet(vpath(f"{kind}_{split}{TAG}.parquet"))
        if sample_filter is not None:
            lf = lf.filter(sample_filter)
        else:
            lf = lf.filter(pl.col("x_key").is_between(d["x_key"].min(), d["x_key"].max()))
        d = d.join(lf.collect(engine="streaming"), on=["x_key", "s1_key"], how="left")
    return d


def load(split: str, cols, x_frac: float = 1.0, fold=None, seed: int = 0, stage: int = 1) -> pl.DataFrame:
    base_cols = [c for c in cols if c not in S2_FEATURES and c not in S3_FEATURES]
    if stage >= 2 and "s1_key" not in base_cols:
        base_cols.append("s1_key")
    lf = pl.scan_parquet(feat_files(split)).select(base_cols)
    if fold is not None:
        lf = lf.filter(pl.col("fold") == fold)
    sample = None
    if x_frac < 1.0:
        sample = (pl.col("x_key").hash(seed=seed) % 10_000) < int(x_frac * 10_000)
        lf = lf.filter(sample)
    d = lf.collect(engine="streaming")
    if stage >= 2:
        d = _join_s2(d, split, sample, stage)
    return d


def to_xy(d: pl.DataFrame, feats=FEATURES):
    X = d.select([pl.col(c).cast(pl.Float32) for c in feats]).to_numpy()
    y = d["label"].to_numpy().astype(np.float32) if "label" in d.columns else None
    return X, y


def prepare(d: pl.DataFrame, feats=FEATURES, es_frac: float = 0.1):
    """numpy training matrix + early-stopping mask; the caller drops the polars frame afterwards."""
    is_es = ((d["x_key"].hash(seed=99) % 1000) < int(es_frac * 1000)).to_numpy()
    X, y = to_xy(d, feats)
    return X, y, is_es


def fit(X, y, is_es, rounds: int, feats=FEATURES, params=None):
    dtr = lgb.Dataset(X[~is_es], y[~is_es], feature_name=feats, free_raw_data=True)
    dva = lgb.Dataset(X[is_es], y[is_es], reference=dtr)
    m = lgb.train(params or PARAMS, dtr, rounds, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)])
    return m


def oof(x_frac: float, rounds: int, stage: int = 1) -> None:
    feats = feature_list(stage)
    base = ["x_key", "s1_key", "fold", "label"]
    preds = []
    for f in (0, 1):
        tr = load("train", base + feats, x_frac=x_frac, fold=1 - f, stage=stage)
        print(f"fold {f}: training on {tr.height:,} pairs (pos {tr['label'].mean():.3f})", flush=True)
        X, y, is_es = prepare(mask_vocab(tr, VOCAB_DROPOUT), feats)
        del tr
        m = fit(X, y, is_es, rounds, feats)
        del X, y
        m.save_model(str(artefact(f"lgb_fold{f}.txt", stage)))
        for fp in feat_files("train"):
            te = pl.read_parquet(fp, columns=base + FEATURES).filter(pl.col("fold") == f)
            if stage >= 2:
                te = _join_s2(te, "train", stage=stage)
            p = m.predict(to_xy(te, feats)[0], num_threads=10)
            preds.append(te.select("x_key", "s1_key", "label").with_columns(pl.Series("p", p.astype(np.float32))))
            del te
    pl.concat(preds).write_parquet(artefact("oof.parquet", stage))
    imp = sorted(zip(feats, m.feature_importance("gain")), key=lambda t: -t[1])
    print("top features:", [(k, round(v / 1e6, 1)) for k, v in imp[:20]])


def oof_predict(stage: int = 1, masked: bool = True) -> None:
    """Re-predict out-of-fold with the saved fold models. masked=True hides the supervised word rates
    for every record: a proxy for performance on a country whose vocabulary was never seen (France)."""
    feats = feature_list(stage)
    base = ["x_key", "s1_key", "fold", "label"]
    preds = []
    for f in (0, 1):
        m = lgb.Booster(model_file=str(artefact(f"lgb_fold{f}.txt", stage)))
        for fp in feat_files("train"):
            te = pl.read_parquet(fp, columns=base + FEATURES).filter(pl.col("fold") == f)
            if stage >= 2:
                te = _join_s2(te, "train", stage=stage)
            if masked:
                te = mask_vocab(te, 1.0)
            p = m.predict(to_xy(te, feats)[0], num_threads=10)
            preds.append(te.select("x_key", "s1_key", "label").with_columns(pl.Series("p", p.astype(np.float32))))
            del te
    name = "oof_masked.parquet" if masked else "oof.parquet"
    pl.concat(preds).write_parquet(artefact(name, stage))


def final(x_frac: float, rounds: int, stage: int = 1) -> None:
    feats = feature_list(stage)
    d = load("train", ["x_key", "s1_key", "label"] + feats, x_frac=x_frac, stage=stage)
    print(f"final: training on {d.height:,} pairs", flush=True)
    X, y, is_es = prepare(mask_vocab(d, VOCAB_DROPOUT), feats)
    del d
    m = fit(X, y, is_es, rounds, feats)
    m.save_model(str(artefact("lgb_final.txt", stage)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["oof", "final", "oof_masked"], required=True)
    ap.add_argument("--x-frac", type=float, default=0.3)
    ap.add_argument("--rounds", type=int, default=1500)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], default=1)
    a = ap.parse_args()
    if a.mode == "oof_masked":
        oof_predict(a.stage, masked=True)
    else:
        (oof if a.mode == "oof" else final)(a.x_frac, a.rounds, a.stage)
