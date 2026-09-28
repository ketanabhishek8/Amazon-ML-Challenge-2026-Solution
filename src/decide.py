# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Turn pair probabilities into S1 -> [X] assignments and score them (macro F0.5).

Each X record is linked to at most one S1 (its argmax candidate) when p > t.
"""
import argparse

import numba
import numpy as np
import polars as pl

from blocking import id_key
from featurize import train_labels
from io_utils import vpath, work_dir


def assign(pred: pl.DataFrame, t: float) -> pl.DataFrame:
    """pred: x_key, s1_key, p -> x_key, s1_key for the chosen links."""
    best = pred.sort("p", descending=True).group_by("x_key", maintain_order=True).first()
    return best.filter(pl.col("p") > t).select("x_key", "s1_key")


@numba.njit(cache=True)
def _f05(tp, k, n):
    if n == 0:
        return 1.0 if k == 0 else 0.0
    if k == 0 or tp == 0:
        return 0.0
    p = tp / k
    r = tp / n
    return 1.25 * p * r / (0.25 * p + r)


@numba.njit(cache=True)
def _poibin(ps):
    """Distribution of the number of successes of independent Bernoullis."""
    d = np.zeros(len(ps) + 1)
    d[0] = 1.0
    for i in range(len(ps)):
        for c in range(i + 1, 0, -1):
            d[c] = d[c] * (1 - ps[i]) + d[c - 1] * ps[i]
        d[0] *= 1 - ps[i]
    return d


@numba.njit(parallel=True, cache=True)
def _choose_k(offsets, probs, out_k, max_k):
    """For each S1 group (probs sorted desc), pick k maximising E[F0.5] of predicting the top k."""
    for g in numba.prange(len(offsets) - 1):
        ps = probs[offsets[g]:offsets[g + 1]]
        m = min(len(ps), max_k)
        best_k, best_v = 0, -1.0
        for k in range(m + 1):
            da = _poibin(ps[:k])
            db = _poibin(ps[k:])
            v = 0.0
            for a in range(len(da)):
                if da[a] < 1e-12:
                    continue
                for b in range(len(db)):
                    if db[b] < 1e-12:
                        continue
                    v += da[a] * db[b] * _f05(a, k, a + b)
            if v > best_v:
                best_v, best_k = v, k
        out_k[g] = best_k


def assign_expected_f(pred: pl.DataFrame, temp: float = 1.0, bias: float = 0.0,
                      min_p: float = 0.02, max_k: int = 25) -> pl.DataFrame:
    """Per-S1 expected-F0.5 optimal decision over the X records whose argmax is that S1.
    Probabilities can be recalibrated as sigmoid(temp * logit(p) + bias)."""
    best = pred.sort("p", descending=True).group_by("x_key", maintain_order=True).first()
    lg = (pl.col("p").clip(1e-6, 1 - 1e-6) / (1 - pl.col("p").clip(1e-6, 1 - 1e-6))).log()
    best = best.with_columns((1 / (1 + (-(temp * lg + bias)).exp())).alias("q")).filter(pl.col("q") >= min_p)
    best = best.sort(["s1_key", "q"], descending=[False, True])
    s1 = best["s1_key"].to_numpy()
    starts = np.flatnonzero(np.r_[True, s1[1:] != s1[:-1]])
    offsets = np.r_[starts, len(s1)].astype(np.int64)
    ks = np.zeros(len(starts), dtype=np.int64)
    _choose_k(offsets, best["q"].to_numpy().astype(np.float64), ks, max_k)
    rank = np.arange(len(s1)) - np.repeat(starts, np.diff(offsets))
    keep = rank < np.repeat(ks, np.diff(offsets))
    return best.filter(pl.Series(keep)).select("x_key", "s1_key")


def macro_f05_fast(links: pl.DataFrame, s1_keys: pl.Series, truth: pl.DataFrame) -> dict:
    """Vectorised macro F0.5. links/truth: (x_key, s1_key). Returns overall score and per-group."""
    tp = links.join(truth, on=["x_key", "s1_key"], how="inner").group_by("s1_key").len("tp")
    npred = links.group_by("s1_key").len("npred")
    ntrue = truth.group_by("s1_key").len("ntrue")
    d = (pl.DataFrame({"s1_key": s1_keys}).join(npred, on="s1_key", how="left").join(ntrue, on="s1_key", how="left")
         .join(tp, on="s1_key", how="left").fill_null(0))
    p = pl.col("tp") / pl.col("npred")
    r = pl.col("tp") / pl.col("ntrue")
    f = (pl.when((pl.col("ntrue") == 0) & (pl.col("npred") == 0)).then(1.0)
         .when(pl.col("tp") == 0).then(0.0)
         .otherwise(1.25 * p * r / (0.25 * p + r)))
    d = d.with_columns(f.alias("f"))
    return d


def evaluate_oof(ts, oof_name: str = "oof.parquet") -> None:
    oof = pl.read_parquet(vpath(oof_name))
    truth = train_labels().rename({"true_s1": "s1_key"})
    s1 = pl.read_parquet(vpath("norm") / "train_s1.parquet").select(id_key().alias("s1_key"), "country")
    # blocking recall ceiling
    rec = oof.filter(pl.col("label")).select("x_key").n_unique() / truth.height
    print(f"candidate recall (links): {rec:.4f}")
    for t in ts:
        d = macro_f05_fast(assign(oof, t), s1["s1_key"], truth).join(s1, on="s1_key")
        by = d.group_by("country").agg(pl.col("f").mean()).sort("country")
        single = d.filter(pl.col("ntrue") == 0)["f"].mean()
        print(f"t={t:.2f} F0.5={d['f'].mean():.5f} " + " ".join(f"{c}={v:.5f}" for c, v in by.iter_rows())
              + f" singletons={single:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", default="0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--oof", default="oof.parquet", help="oof.parquet (stage 1) or oof_s2.parquet (stage 2)")
    a = ap.parse_args()
    evaluate_oof([float(v) for v in a.ts.split(",")], a.oof)
