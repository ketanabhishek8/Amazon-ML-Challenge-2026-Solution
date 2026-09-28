# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Pre-upload gates (label-free): (1) test link counts per country vs reference versions;
(2) train-vs-test drift of every model feature on each X's top blocking pair (US/India)."""
import glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, polars as pl
from features import FEATURES
ver, refs = sys.argv[1], sys.argv[2:]
x = pl.concat([pl.read_parquet(f"{ver}norm/test_s{i}.parquet", columns=["id", "country"]) for i in (2, 3)])
x = x.select((pl.col("id").str.slice(1, 1).cast(pl.Int64) * 10_000_000_000 + pl.col("id").str.slice(3).cast(pl.Int64)).alias("x_key"), "country")
def links(v, t):
    top = pl.scan_parquet(f"{v}test_pred.parquet").select("x_key", "p").group_by("x_key").agg(pl.col("p").max()).collect(engine="streaming")
    return top.filter(pl.col("p") >= t).join(x, on="x_key").group_by("country").len(v)
t = float(os.environ.get("GATE_T", "0.7"))
tab = links(ver, t)
for r in refs:
    tab = tab.join(links(r, 0.7), on="country")
for r in refs:
    tab = tab.with_columns(((pl.col(ver) / pl.col(r) - 1) * 100).round(2).alias(f"% vs {r}"))
print(tab.sort("country"))
lo, hi = float(os.environ.get("GATE_LO", "-0.5")), float(os.environ.get("GATE_HI", "0.5"))
ok = all(lo <= v <= hi for c, v in zip(tab["country"], tab[f"% vs {refs[0]}"]) if c in ("US", "India"))
print(f"GATE link-count parity (US/India within {lo:+}%..{hi:+}% of", refs[0], "):", "PASS" if ok else "FAIL")
# drift: standardized mean difference, train vs test, top blocking pair per X
feats = [f for f in FEATURES]
for c in ("US", "India"):
    tr = pl.scan_parquet(glob.glob(f"{ver}feat/train_{c}_*.parquet")).filter(pl.col("blk_rank") == 0).select(feats).collect()
    te = pl.scan_parquet(glob.glob(f"{ver}feat/test_{c}_*.parquet")).filter(pl.col("blk_rank") == 0).select(feats).collect()
    rows = []
    for f in feats:
        a, b = tr[f].cast(pl.Float64).drop_nulls().drop_nans(), te[f].cast(pl.Float64).drop_nulls().drop_nans()
        sd = a.std() or 1.0
        rows.append((f, round(((b.mean() or 0) - (a.mean() or 0)) / sd, 3), round(a.mean() or 0, 3), round(b.mean() or 0, 3)))
    d = pl.DataFrame(rows, schema=["feature", "smd", "train_mean", "test_mean"], orient="row").sort(pl.col("smd").abs(), descending=True)
    print(f"{c}: largest train->test shifts (standardized mean difference)"); print(d.head(8))
    new = [f for f in ("ex_word_lrate", "ex_s1r_min_common_r", "ex_nokeep", "n_addr_hit", "addr_hit_uniq", "ad_margin2") if f in feats]
    if new:
        print(f"{c}: v9 features"); print(d.filter(pl.col("feature").is_in(new)))
sys.exit(0 if ok else 3)
