# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Score test candidate pairs, assign, and write output/matching_results.tsv + candidate_pairs.tsv."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from blocking import id_key
from decide import assign
from features import FEATURES
from io_utils import vpath, work_dir
from train import TAG, _join_s2, artefact, feat_files, feature_list, to_xy


def id_map(split: str) -> pl.DataFrame:
    return pl.concat([
        pl.read_parquet(work_dir() / "raw" / f"{split}_source{i}.parquet", columns=["entity_id"])
        for i in (1, 2, 3)
    ]).select(id_key("entity_id").alias("key"), "entity_id")


def write_lists(s1_ids: pl.DataFrame, pairs: pl.DataFrame, ids: pl.DataFrame, col: str, path: Path) -> None:
    """s1_ids: ordered S1 entity ids; pairs: (s1_key, x_key)."""
    lists = (
        pairs.join(ids.rename({"key": "x_key", "entity_id": "xid"}), on="x_key")
        .sort("xid")
        .group_by("s1_key")
        .agg(pl.col("xid").unique(maintain_order=True).str.join(",").alias(col))
    )
    out = (
        s1_ids.with_columns(id_key("entity_id").alias("s1_key"))
        .join(lists, on="s1_key", how="left", maintain_order="left")
        .select(pl.col("entity_id").alias("source1_entity_id"), pl.col(col).fill_null(""))
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"source1_entity_id\t{col}\n")
        for a, b in out.iter_rows():
            f.write(f"{a}\t{b}\n")
    print(f"wrote {path} rows={out.height:,} non-empty={(out[col] != '').sum():,}")


def score(stage: int, model_paths) -> pl.DataFrame:
    """Pair probabilities on every test candidate pair, averaged over the given models (by default the
    two out-of-fold models, whose calibration is exactly what the threshold was tuned on)."""
    models = [lgb.Booster(model_file=str(p)) for p in model_paths]
    feats = feature_list(stage)
    preds = []
    for f in feat_files("test"):
        d = pl.read_parquet(f, columns=["x_key", "s1_key"] + FEATURES)
        if stage >= 2:
            d = _join_s2(d, "test", stage=stage)
        X = to_xy(d, feats)[0]
        p = np.mean([m.predict(X, num_threads=10) for m in models], axis=0)
        preds.append(d.select("x_key", "s1_key").with_columns(pl.Series("p", p.astype(np.float32))))
    return pl.concat(preds)


def use_for_unseen_countries(pred: pl.DataFrame, alt: pl.DataFrame, s1_ids: pl.DataFrame) -> pl.DataFrame:
    """For S1 entities of countries that have no labelled training data (found from the data, never a fixed
    list), take the probabilities of `alt` (the model without the cross-encoder) instead of `pred`. Every
    candidate pair of an S2/S3 record belongs to one country, so each record is decided by one model."""
    seen = pl.read_parquet(work_dir() / "raw" / "train_source1.parquet", columns=["country"])["country"].unique()
    s1c = s1_ids.select(id_key("entity_id").alias("s1_key"), "country")
    unseen = s1c.filter(~pl.col("country").is_in(seen.implode()))
    print("countries without labelled training data (model without the cross-encoder):",
          sorted(unseen["country"].unique().to_list()))
    keys = unseen["s1_key"].implode()
    return pl.concat([pred.filter(~pl.col("s1_key").is_in(keys)),
                      alt.select(pred.columns).filter(pl.col("s1_key").is_in(keys))])


def _num_class(best: pl.DataFrame, split: str) -> pl.DataFrame:
    """Adds `ndiff`: both records carry house/unit numbers and share none (the class where decoys concentrate)."""
    nums = lambda c: pl.col(c).str.split(" ").list.eval(pl.element().str.strip_chars_start("0").filter(pl.element() != "")).list.unique()
    from blocking import load_norm
    s1 = load_norm(split, 1, ["nums"]).select(pl.col("key").alias("s1_key"), nums("nums").alias("_ss"))
    x = pl.concat([load_norm(split, i, ["nums"]) for i in (2, 3)]).select(pl.col("key").alias("x_key"), nums("nums").alias("_xs"))
    d = best.join(s1, on="s1_key", how="left").join(x, on="x_key", how="left")
    nd = ((pl.col("_xs").list.len() > 0) & (pl.col("_ss").list.len() > 0)
          & (pl.col("_xs").list.set_intersection("_ss").list.len() == 0)).fill_null(False)
    return d.with_columns(nd.alias("ndiff")).drop("_ss", "_xs")


def label_shift(best: pl.DataFrame, s1_country: pl.DataFrame) -> pl.DataFrame:
    """Prior-shift correction (Saerens et al. 2002) of the top-pair probabilities, per (country, number class), for
    countries with labelled training data. Test has ~2x the distractors of train, which a model calibrated on train
    cannot see; EM re-estimates the genuine share on test from the model's own probabilities and rescales them."""
    oof = pl.read_parquet(vpath("oof_s2.parquet"), columns=["x_key", "s1_key", "p", "label"])
    tr = oof.sort("p", descending=True).group_by("x_key", maintain_order=True).first().filter(pl.col("p") > 0.02)
    trc = pl.read_parquet(work_dir() / "raw" / "train_source1.parquet", columns=["entity_id", "country"]).select(
        id_key("entity_id").alias("s1_key"), "country")
    tr = _num_class(tr.join(trc, on="s1_key"), "train")
    prior = tr.group_by("country", "ndiff").agg(pl.col("label").mean().alias("pi_s"))
    d = _num_class(best.join(s1_country, on="s1_key", how="left"), "test").join(prior, on=["country", "ndiff"], how="left")
    out = []
    for (c, nd), g in d.group_by(["country", "ndiff"]):
        if g["pi_s"][0] is None:  # no training labels for this country: leave unchanged
            out.append(g.with_columns(pl.col("p").alias("q"))); continue
        pis = float(g["pi_s"][0]); p = g["p"].to_numpy().astype(np.float64).clip(1e-6, 1 - 1e-6); m = p > 0.02; pit = pis
        for _ in range(200):
            a = pit / pis * p[m]; b = (1 - pit) / (1 - pis) * (1 - p[m]); pit = float((a / (a + b)).mean())
        q = p.copy(); a = pit / pis * p[m]; b = (1 - pit) / (1 - pis) * (1 - p[m]); q[m] = a / (a + b)
        print(f"label shift {c} {'number-different' if nd else 'other'}: genuine share train {pis:.3f} -> test {pit:.3f}")
        out.append(g.with_columns(pl.Series("q", q.astype(np.float32))))
    return pl.concat(out).select("x_key", "s1_key", "p", "q")


def assign_by_country(pred: pl.DataFrame, t: float, t_unseen, s1_ids: pl.DataFrame, shift: bool = False) -> pl.DataFrame:
    """Argmax per S2/S3 record; threshold t, or t_unseen for countries without labelled training data.
    shift=True applies the label-shift correction (countries with labels) before thresholding."""
    if t_unseen is None and not shift:
        return assign(pred, t)
    t_unseen = t if t_unseen is None else t_unseen
    if shift:
        best = pred.sort("p", descending=True).group_by("x_key", maintain_order=True).first()
        s1c = s1_ids.select(id_key("entity_id").alias("s1_key"), "country")
        pred = label_shift(best, s1c).with_columns(pl.col("q").alias("p")).drop("q")
    seen = pl.read_parquet(work_dir() / "raw" / "train_source1.parquet", columns=["country"])["country"].unique()
    unseen = s1_ids.filter(~pl.col("country").is_in(seen.implode())).select(id_key("entity_id").alias("s1_key"))
    best = pred.sort("p", descending=True).group_by("x_key", maintain_order=True).first()
    best = best.join(unseen.with_columns(pl.lit(True).alias("_u")), on="s1_key", how="left")
    thr = pl.when(pl.col("_u").fill_null(False)).then(t_unseen).otherwise(t)
    return best.filter(pl.col("p") > thr).select("x_key", "s1_key")


def run(t: float, out_dir: Path, stage: int, model_paths, from_saved: bool = False, unseen_from: str = "",
        t_unseen=None, shift: bool = False) -> None:
    s1_ids = pl.read_parquet(work_dir() / "raw" / "test_source1.parquet", columns=["entity_id", "country"])
    if from_saved:  # re-threshold the previously saved final test probabilities (no rescoring)
        pred = pl.read_parquet(vpath(f"test_pred{TAG}.parquet"))
    else:
        pred = score(stage, model_paths)
    if unseen_from:
        pred = use_for_unseen_countries(pred, pl.read_parquet(vpath(unseen_from)), s1_ids)
    if not from_saved or unseen_from:
        pred.write_parquet(vpath(f"test_pred{TAG}.parquet"))
    links = assign_by_country(pred, t, t_unseen, s1_ids, shift)
    ids = id_map("test")
    write_lists(s1_ids, links, ids, "matched_entity_ids", out_dir / "matching_results.tsv")
    write_lists(s1_ids, pred.select("s1_key", "x_key").unique(), ids, "candidate_entity_ids", out_dir / "candidate_pairs.tsv")
    # sanity: per-country link stats (compare with train: ~3.46 links per S1, 5.6% singletons)
    st = (s1_ids.with_columns(id_key("entity_id").alias("s1_key"))
          .join(links.group_by("s1_key").len("n"), on="s1_key", how="left").fill_null(0)
          .group_by("country").agg(pl.len().alias("s1"), pl.col("n").mean().alias("mean_links"),
                                   (pl.col("n") == 0).mean().alias("empty_frac")).sort("country"))
    print(st)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--scores-only", action="store_true",
                    help="stage 1: only write test_pred_stage1.parquet (input to stage2.py --split test)")
    ap.add_argument("--t", type=float, default=None)
    ap.add_argument("--out", default="output")
    ap.add_argument("--model", default=None, help="single model file; default: average of the 2 fold models")
    ap.add_argument("--from-saved", action="store_true", help="reuse saved test_pred.parquet, only re-threshold")
    ap.add_argument("--unseen-from", default="", help="saved test predictions (e.g. test_pred_noce.parquet) to use for "
                                                      "countries without labelled training data")
    ap.add_argument("--t-unseen", type=float, default=None,
                    help="threshold for countries without labelled training data (default: --t)")
    ap.add_argument("--label-shift", action="store_true", help="EM prior-shift correction for countries with training labels")
    a = ap.parse_args()
    models = [Path(a.model)] if a.model else [artefact(f"lgb_fold{f}.txt", a.stage) for f in (0, 1)]
    if a.scores_only:
        score(a.stage, models).write_parquet(vpath(f"test_pred_stage{a.stage}{TAG}.parquet"))
    else:
        if a.t is None:
            ap.error("--t is required unless --scores-only")
        run(a.t, Path(a.out), a.stage, models, a.from_saved, a.unseen_from, a.t_unseen, a.label_shift)
