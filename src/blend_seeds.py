# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Average stage-2 probabilities over seeds. Usage:
  python blend_seeds.py --out-ver v11s_ --oof v11_oof_s2.parquet v11_oof_s2_s101.parquet ... \
                        --test v11_test_pred.parquet v11_test_pred_stage2_s101.parquet ...
Writes <out-ver>oof_s2.parquet (x_key, s1_key, label, p) and <out-ver>test_pred.parquet (x_key, s1_key, p)."""
import argparse
import polars as pl

ap = argparse.ArgumentParser()
ap.add_argument("--out-ver", required=True); ap.add_argument("--oof", nargs="+", required=True); ap.add_argument("--test", nargs="+", required=True)
a = ap.parse_args()


def avg(files, keep_label):
    base = pl.read_parquet(files[0], columns=["x_key", "s1_key"] + (["label"] if keep_label else []) + ["p"]).rename({"p": "p0"})
    for i, f in enumerate(files[1:], 1):
        base = base.join(pl.read_parquet(f, columns=["x_key", "s1_key", "p"]).rename({"p": f"p{i}"}), on=["x_key", "s1_key"])
    cols = [f"p{i}" for i in range(len(files))]
    return base.with_columns(pl.mean_horizontal(cols).cast(pl.Float32).alias("p")).drop(cols)


o = avg(a.oof, True); t = avg(a.test, False)
o.write_parquet(f"{a.out_ver}oof_s2.parquet"); t.write_parquet(f"{a.out_ver}test_pred.parquet")
print(f"averaged {len(a.oof)} seeds: oof {o.height:,} pairs, test {t.height:,} pairs")
