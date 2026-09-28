# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Step 0: integrity + quality check of the GPU cross-encoder scores (ce3_*.parquet in work/) before building v11."""
import numpy as np, polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

tr3, te3 = pl.read_parquet("ce3_train.parquet"), pl.read_parquet("ce3_test.parquet")
band_tr = pl.read_parquet("v9b_ce_band_train.parquet", columns=["x_key", "s1_key", "p", "label", "fold"])
band_te = pl.read_parquet("v10_ce12_band_test.parquet", columns=["x_key", "s1_key"])
print(f"rows: ce3_train {tr3.height:,} (expect {band_tr.height:,}) | ce3_test {te3.height:,} (expect {band_te.height:,})")
print("joins:", band_tr.join(tr3, on=["x_key", "s1_key"]).height, band_te.join(te3, on=["x_key", "s1_key"]).height,
      "| nulls/NaN:", tr3["ce_logit"].is_null().sum() + tr3["ce_logit"].is_nan().sum(), te3["ce_logit"].is_null().sum() + te3["ce_logit"].is_nan().sum())
d = (band_tr.join(pl.read_parquet("v9b_ce_train.parquet").rename({"ce_logit": "c6"}), on=["x_key", "s1_key"])
     .join(pl.read_parquet("v10_ce12_train.parquet").rename({"ce_logit": "c12"}), on=["x_key", "s1_key"])
     .join(tr3.rename({"ce_logit": "c3"}), on=["x_key", "s1_key"]))
y = d["label"].cast(pl.Float64).to_numpy(); p = np.clip(d["p"].cast(pl.Float64).to_numpy(), 1e-6, 1 - 1e-6)
lg, f = np.log(p / (1 - p)), d["fold"].to_numpy()
ll = lambda q: float(-np.mean(y * np.log(np.clip(q, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(np.clip(1 - q, 1e-6, 1 - 1e-6))))
sig = lambda z: 1 / (1 + np.exp(-z))


def blend(X):
    o = np.empty(len(y))
    for k in (0, 1):
        m = f == k; o[m] = LogisticRegression(max_iter=500).fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    return o


print(f"band {len(y):,} pairs | alone log-loss: GBDT {ll(p):.4f} | CE6 {ll(sig(d['c6'].to_numpy())):.4f} | "
      f"CE12 {ll(sig(d['c12'].to_numpy())):.4f} | CE3 (GPU e5-base) {ll(sig(d['c3'].to_numpy())):.4f}")
for nm, X in (("GBDT+CE6+CE12 (v10)", np.c_[lg, d["c6"], d["c12"]]), ("GBDT+CE6+CE12+CE3 (v11)", np.c_[lg, d["c6"], d["c12"], d["c3"]])):
    q = blend(X)
    print(f"  {nm:24s} log-loss {ll(q):.4f} | AUC {roc_auc_score(y, q):.4f} | wrong decisions @0.7 {int(((q > 0.7) != (y > 0.5)).sum()):,}")
