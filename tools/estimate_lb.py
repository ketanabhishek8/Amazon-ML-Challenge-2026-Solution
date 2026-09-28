# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Label-free leaderboard estimate. Samples plausible truths from a version's own (calibrated) test
probabilities, scores its links against them per country, and corrects with that version's train offset
(actual out-of-fold F0.5 minus the same estimate on train). Usage: python estimate_lb.py v5_ v7_ v8_ [--t 0.7]"""
import argparse, os, sys
os.environ.setdefault("ER_WORK", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, polars as pl
from blocking import id_key, load_norm
from decide import assign, macro_f05_fast
from featurize import train_labels
from io_utils import work_dir

def sample_truth(pred, seed):
    d = pred.filter(pl.col("p") > 1e-4).sort(["x_key", "p"], descending=[False, True])
    d = d.with_columns(pl.col("p").sum().over("x_key").alias("_s"))
    d = d.with_columns((pl.col("p") / pl.max_horizontal(pl.col("_s"), pl.lit(1.0))).cum_sum().over("x_key").alias("_c"))
    xs = d.select("x_key").unique()
    xs = xs.with_columns(pl.Series("_u", np.random.default_rng(seed).random(xs.height)))
    return d.join(xs, on="x_key").filter(pl.col("_c") >= pl.col("_u")).sort(["x_key", "_c"]).group_by("x_key").first().select("x_key", "s1_key")

def per_country(links, s1, truth):
    f = macro_f05_fast(links, s1["key"], truth)
    return f.join(s1.select(pl.col("key").alias("s1_key"), "country"), on="s1_key").group_by("country").agg(pl.col("f").mean())

ap = argparse.ArgumentParser()
ap.add_argument("versions", nargs="+")
ap.add_argument("--t", type=float, default=0.7)
ap.add_argument("--oof", default="oof_s2.parquet")
ap.add_argument("--test", default="test_pred.parquet")
a = ap.parse_args()
W = work_dir()
truth = train_labels().rename({"true_s1": "s1_key"})
s1te = pl.read_parquet(W / "raw/test_source1.parquet", columns=["entity_id", "country"]).select(id_key("entity_id").alias("key"), "country")
w = s1te.group_by("country").len().with_columns((pl.col("len") / pl.col("len").sum()).alias("w")).drop("len")
for v in a.versions:
    os.environ["ER_VER"] = v
    oof = pl.read_parquet(W / f"{v}{a.oof}", columns=["x_key", "s1_key", "p"])
    s1tr = pl.read_parquet(W / "v6_norm/train_s1.parquet", columns=["id", "country"]).select(id_key("id").alias("key"), "country")
    lt = assign(oof, a.t)
    act = per_country(lt, s1tr, truth).rename({"f": "act"})
    est = per_country(lt, s1tr, sample_truth(oof, 1)).rename({"f": "est"})
    off = float(act.join(est, on="country").select((pl.col("act") - pl.col("est")).mean()).item())
    tp = pl.read_parquet(W / f"{v}{a.test}", columns=["x_key", "s1_key", "p"])
    lk = assign(tp, a.t)
    e = pl.concat([per_country(lk, s1te, sample_truth(tp, sd)) for sd in (1, 2)]).group_by("country").agg(pl.col("f").mean())
    e = e.with_columns((pl.col("f") + off).alias("f")).join(w, on="country").sort("country")
    lb = float((e["f"] * e["w"]).sum())
    print(f"{v} t={a.t}: train OOF {float(act.join(w, on='country', how='left')['act'].mean()):.5f} | offset {off:+.4f} | estimated test "
          + " ".join(f"{c}={f:.4f}" for c, f in zip(e["country"], e["f"])) + f" | ESTIMATED LEADERBOARD {lb:.5f}", flush=True)
