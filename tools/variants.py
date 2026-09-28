# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Layer C: policy variants of a finished version's test output, for paired leaderboard uploads that differ in
exactly one decision. Reads <ver>test_pred.parquet (final probabilities); writes output_<ver><variant>/.
  twin_off : unlink "decoy-twin" groups = >= 2 records assigned to the same S1 that share a house number the S1
             does not have, while another record from the same source carries the S1's number
  twin_on  : link those groups when their mean probability >= 0.3 (the opposite hypothesis)
  newc     : threshold --tn (instead of --t) for countries that have no labelled training data (found from the
             data: countries present in test but absent from train, never a hard-coded list)
Usage: python variants.py v9_ twin_off [--t 0.7] [--report]"""
import argparse, os, sys
from pathlib import Path
os.environ.setdefault("ER_WORK", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import polars as pl
from blocking import id_key
from predict import id_map, write_lists

ap = argparse.ArgumentParser()
ap.add_argument("ver"); ap.add_argument("variant", choices=["twin_off", "twin_on", "newc"])
ap.add_argument("--t", type=float, default=0.7); ap.add_argument("--tn", type=float, default=0.6)
ap.add_argument("--report", action="store_true")
a = ap.parse_args()
W = Path(os.environ["ER_WORK"])
nums = lambda c: pl.col(c).str.split(" ").list.eval(pl.element().str.strip_chars_start("0").filter(pl.element() != "")).list.unique()

pred = pl.read_parquet(W / f"{a.ver}test_pred.parquet", columns=["x_key", "s1_key", "p"])
top = pred.sort("p", descending=True).group_by("x_key", maintain_order=True).first()
s1 = pl.read_parquet(W / "v6_norm/test_s1.parquet", columns=["id", "country", "nums"]).select(
    id_key("id").alias("s1_key"), "country", nums("nums").alias("ss"))
link = pl.col("p") > a.t

if a.variant.startswith("twin"):
    x = pl.concat([pl.read_parquet(W / f"v6_norm/test_s{i}.parquet", columns=["id", "nums"]) for i in (2, 3)]).select(
        id_key("id").alias("x_key"), nums("nums").alias("xs"), (id_key("id") // 10_000_000_000).alias("src"))
    d = top.join(x, on="x_key").join(s1, on="s1_key")
    d = d.with_columns(pl.col("xs").list.set_intersection("ss").list.len().alias("_nc"),
                       pl.col("xs").list.set_difference("ss").list.sort().list.join(" ").alias("_xo"))
    d = d.with_columns(((pl.col("xs").list.len() > 0) & (pl.col("ss").list.len() > 0) & (pl.col("_nc") == 0)).alias("_nd"))
    sup = d.filter(pl.col("_nc") > 0).group_by("s1_key", "src").len("_sup")
    d = d.join(sup, on=["s1_key", "src"], how="left").with_columns(pl.col("_sup").fill_null(0))
    d = d.with_columns(pl.when(pl.col("_nd")).then(pl.len().over("s1_key", "_nd", "_xo")).otherwise(0).alias("_grp"))
    twin = pl.col("_nd") & (pl.col("_grp") >= 2) & (pl.col("_sup") > 0)
    d = d.with_columns(twin.alias("twin"), pl.col("p").mean().over("s1_key", "_xo").alias("_gp"))
    if a.variant == "twin_off":
        link = link & ~pl.col("twin")
    else:
        link = link | (pl.col("twin") & (pl.col("_gp") >= 0.3))
    top = d
else:
    tr = set(pl.read_parquet(W / "raw/train_source1.parquet", columns=["country"])["country"].unique().to_list())
    new = [c for c in s1["country"].unique().to_list() if c not in tr]
    print("countries without labelled training data:", new)
    top = top.join(s1.select("s1_key", "country"), on="s1_key")
    link = pl.when(pl.col("country").is_in(new)).then(pl.col("p") > a.tn).otherwise(pl.col("p") > a.t)

top = top.with_columns(link.alias("_link"))
base_n = int((top["p"] > a.t).sum()); new_n = int(top["_link"].sum())
print(f"{a.ver}{a.variant}: links {new_n:,} vs base {base_n:,} ({new_n - base_n:+,})")
if "twin" in top.columns:
    print(top.filter(pl.col("twin")).join(s1.select("s1_key", "country"), on="s1_key", suffix="_c")
          .group_by("country").agg(pl.len().alias("twin_records"), (pl.col("p") > a.t).sum().alias("base_linked"),
                                   pl.col("_link").sum().alias("variant_linked")).sort("country"))
if not a.report:
    links = top.filter(pl.col("_link")).select("x_key", "s1_key")
    s1_ids = pl.read_parquet(W / "raw/test_source1.parquet", columns=["entity_id"])
    ids = id_map("test")
    tag = a.variant + (f"_t{round(a.tn * 100):02d}" if a.variant == "newc" else "")
    out = W.parent / f"output_{a.ver.rstrip('_')}_{tag}"
    write_lists(s1_ids, links, ids, "matched_entity_ids", out / "matching_results.tsv")
    write_lists(s1_ids, pred.select("s1_key", "x_key").unique(), ids, "candidate_entity_ids", out / "candidate_pairs.tsv")
