# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Zero-disk mini-ablation of the hand-written normalization tables (Appendix C).

For each train country, normalizes all S1 records and a random sample of S2/S3 records in memory
(tables on or off), runs the candidate generation, and reports the recall of true links at rank 1
and within the top 10. Nothing is written to disk.

    python ablation_mini.py --tables on
    python ablation_mini.py --tables off
"""
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--tables", choices=["on", "off"], required=True)
ap.add_argument("--n", type=int, default=100_000, help="S2/S3 records sampled per country")
a = ap.parse_args()
if a.tables == "off":
    os.environ["ER_NO_TABLES"] = "1"  # must be set before normalize is imported

import polars as pl  # noqa: E402

import blocking as B  # noqa: E402
import normalize as N  # noqa: E402
from featurize import train_labels  # noqa: E402
from io_utils import work_dir  # noqa: E402

raw = work_dir() / "raw"
smap = N.learn_script_map(write=False)
s1_raw = pl.read_parquet(raw / "train_source1.parquet")
x_raw = pl.concat([pl.read_parquet(raw / f"train_source{i}.parquet") for i in (2, 3)])
lab = train_labels()
for country in sorted(s1_raw["country"].unique().to_list()):  # countries discovered from data
    s1 = N.normalize(s1_raw.filter(pl.col("country") == country), smap).with_columns(B.id_key().alias("key"))
    x = N.normalize(x_raw.filter(pl.col("country") == country).sample(a.n, seed=0), smap).with_columns(B.id_key().alias("key"))
    c = B.block_country(s1, x)
    n_links = x.select(pl.col("key").alias("x_key")).join(lab, on="x_key").height
    hit = c.join(lab, on="x_key").filter(pl.col("s1_key") == pl.col("true_s1"))["blk_rank"]
    print(f"tables={a.tables} {country}: links={n_links:,} recall@1={(hit < 1).sum() / n_links:.4f} "
          f"recall@10={(hit < 10).sum() / n_links:.4f}", flush=True)
