# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""G4 France sanity (label-free): links per S1 and the two targeted classes vs a reference version.
Usage: python gate_france.py v9_ v7_ [--t 0.7]. Classes are defined on <ver>'s France feature files:
  trade-name unique hit = top pair with no shared name word but the only exact street+number candidate
  never-keep word       = top pair whose extra name word never keeps S1's numbers (ex_nokeep == 1)."""
import argparse, glob, os
import polars as pl

ap = argparse.ArgumentParser()
ap.add_argument("ver"); ap.add_argument("ref"); ap.add_argument("--t", type=float, default=0.7)
a = ap.parse_args()
os.chdir(os.path.dirname(os.path.abspath(__file__)))


def links(v):
    p = pl.read_parquet(f"{v}test_pred.parquet", columns=["x_key", "s1_key", "p"])
    top = p.sort("p", descending=True).group_by("x_key", maintain_order=True).first()
    return top.filter(pl.col("p") > a.t).select("x_key", "s1_key", pl.lit(True).alias("linked"))


cols = ["x_key", "s1_key", "ntok_common", "ntok_extra_x", "nnum_x", "nnum_1", "nnum_common", "aa_tset", "ex_nokeep"]
f = pl.concat([pl.read_parquet(p, columns=cols) for p in glob.glob(f"{a.ver}feat/test_France_*.parquet")])
hit = ((pl.col("nnum_common") >= 1) & (pl.col("aa_tset") >= 0.8)).fill_null(False)
f = f.with_columns(hit.alias("hit")).with_columns(pl.col("hit").cast(pl.Int32).sum().over("x_key").alias("n_hit"))
pv = pl.read_parquet(f"{a.ver}test_pred.parquet", columns=["x_key", "s1_key", "p"])
top = f.join(pv, on=["x_key", "s1_key"]).sort("p", descending=True).group_by("x_key", maintain_order=True).first()
classes = {
    "trade-name unique hit": top.filter((pl.col("ntok_common") == 0) & pl.col("hit") & (pl.col("n_hit") == 1)),
    "never-keep word": top.filter(pl.col("ex_nokeep") == 1),
    # mixed words (groupe/france/developpement keep S1's number only ~18%): with a different number they are
    # ~5% genuine by the keep-rate mixture, so a large rise here means false links
    "extra word + different number": top.filter((pl.col("ntok_extra_x") > 0) & (pl.col("nnum_x") > 0) & (pl.col("nnum_1") > 0)
                                                & (pl.col("nnum_common") == 0)),
}
s1 = pl.read_parquet("raw/test_source1.parquet", columns=["entity_id", "country"]).filter(pl.col("country") == "France")
n_s1 = s1.height
for v in (a.ver, a.ref):
    lk = links(v)
    fr = lk.join(f.select("x_key").unique(), on="x_key")
    msg = [f"{v}: France links/S1 {fr.height / n_s1:.4f}"]
    for name, d in classes.items():
        r = d.select("x_key", "s1_key").join(lk, on=["x_key", "s1_key"], how="left")["linked"].fill_null(False).mean()
        msg.append(f"{name}: {d.height:,} pairs linked {r:.3f}")
    print(" | ".join(msg))
