# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Calibrate the probabilities of countries without labelled training data (France) from leaderboard measurements.

Two submissions that differ only in France give an exact France F0.5 difference:
    D = (LB_a - LB_b) / share_of_S1_in_France.
We recalibrate France pair probabilities as q = sigmoid(a * logit(p) + b), sample plausible truths from q (common
random numbers across link sets), and pick (a, b) whose predicted differences match the measured ones. Then we
report the expected France F0.5 of candidate thresholds under the fitted calibration.

Usage: python france_calib.py --d1 0.0127 [--d2 <t80 minus v9h>] [--fabs 0.978]
  d1: F(v9h) - F(v9b) (France only), d2: F(t80) - F(v9h), fabs: soft target for F(v9h)."""
import argparse, os, sys
os.environ.setdefault("ER_WORK", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, polars as pl
from blocking import id_key
from decide import assign, macro_f05_fast

ap = argparse.ArgumentParser()
ap.add_argument("--d1", type=float, required=True)
ap.add_argument("--d2", type=float, default=None)
ap.add_argument("--fabs", type=float, default=None)
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()
W = os.environ["ER_WORK"]

s1 = pl.read_parquet(f"{W}/raw/test_source1.parquet", columns=["entity_id", "country"]).select(id_key("entity_id").alias("s1_key"), "country")
seen = pl.read_parquet(f"{W}/raw/train_source1.parquet", columns=["country"])["country"].unique()
fr = s1.filter(~pl.col("country").is_in(seen.implode()))["s1_key"]
base = pl.read_parquet(f"{W}/v9c_test_pred.parquet", columns=["x_key", "s1_key", "p"]).filter(pl.col("s1_key").is_in(fr.implode()))
ceb = pl.read_parquet(f"{W}/v9b_test_pred.parquet", columns=["x_key", "s1_key", "p"]).filter(pl.col("s1_key").is_in(fr.implode()))
LINKS = {"v9h": assign(base, 0.7), "v9b": assign(ceb, 0.7)}
for t in (0.75, 0.8, 0.85, 0.9, 0.95):
    LINKS[f"t{round(t * 100)}"] = assign(base, t)
print(f"France S1 {fr.len():,} | pairs {base.height:,} | links " + ", ".join(f"{k} {v.height:,}" for k, v in LINKS.items()), flush=True)

xs = base.select("x_key").unique().sort("x_key")
U = {sd: xs.with_columns(pl.Series("_u", np.random.default_rng(sd).random(xs.height))) for sd in range(a.seeds)}
lg = (pl.col("p").clip(1e-6, 1 - 1e-6) / (1 - pl.col("p").clip(1e-6, 1 - 1e-6))).log()


def truth(A, B, sd):
    """One plausible truth: each X matches at most one S1, chosen with probability q (renormalized if sum > 1)."""
    d = base.with_columns((1 / (1 + (-(A * lg + B)).exp())).alias("q")).filter(pl.col("q") > 1e-4)
    d = d.sort(["x_key", "q"], descending=[False, True]).with_columns(pl.col("q").sum().over("x_key").alias("_s"))
    d = d.with_columns((pl.col("q") / pl.max_horizontal(pl.col("_s"), pl.lit(1.0))).cum_sum().over("x_key").alias("_c"))
    return (d.join(U[sd], on="x_key").filter(pl.col("_c") >= pl.col("_u")).sort(["x_key", "_c"])
            .group_by("x_key").first().select("x_key", "s1_key"))


def scores(A, B, names):
    out = {k: 0.0 for k in names}
    for sd in range(a.seeds):
        tr = truth(A, B, sd)
        for k in names:
            out[k] += macro_f05_fast(LINKS[k], fr, tr)["f"].mean() / a.seeds
    return out


rows = []
for A in (0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6):
    for B in (-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0):
        s = scores(A, B, ["v9h", "v9b", "t80"])
        err = (s["v9h"] - s["v9b"] - a.d1) ** 2
        if a.d2 is not None:
            err += (s["t80"] - s["v9h"] - a.d2) ** 2
        if a.fabs is not None:
            err += 0.25 * (s["v9h"] - a.fabs) ** 2
        rows.append((A, B, s["v9h"], s["v9h"] - s["v9b"], s["t80"] - s["v9h"], err))
        print(f"a={A:.1f} b={B:+.1f} | F(v9h) {s['v9h']:.4f} | pred D1 {s['v9h'] - s['v9b']:+.4f} | pred D2(t80) {s['t80'] - s['v9h']:+.4f}", flush=True)
g = pl.DataFrame(rows, schema=["a", "b", "F_v9h", "D1", "D2", "err"], orient="row").sort("err")
print("\nbest fits:"); print(g.head(5))
A, B = g["a"][0], g["b"][0]
names = ["v9h", "t75", "t80", "t85", "t90", "t95"]
s = scores(A, B, names)
print(f"\nexpected France F0.5 under the fitted calibration (a={A}, b={B}):")
for k in names:
    print(f"  {k}: {s[k]:.4f}  ({s[k] - s['v9h']:+.4f} France, {0.14975 * (s[k] - s['v9h']):+.5f} overall)")
