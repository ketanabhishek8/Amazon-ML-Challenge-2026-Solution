# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Compute pair features for all candidate pairs of a split, chunked by X record.

Train uses a 2-fold split grouped by S1 entity: an X record's fold is the fold of its true S1
(distractors: hashed on their own key). Distractor-word token rates are computed out-of-fold.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import polars as pl

from blocking import id_key, load_norm
from features import (ADDR_CLEAN, FIELDS, WORD_ROLE, add_s1_side, addr_drop_tokens, compute, nokeep_words, token_rates,
                      word_roles, word_stats)
from io_utils import vpath, work_dir

CHUNK_PAIRS = 3_000_000


def train_labels() -> pl.DataFrame:
    """x_key -> true s1_key (only matched X records)."""
    gt = pl.read_parquet(work_dir() / "raw" / "train_ground_truth.parquet")
    return (
        gt.filter(pl.col("matched_entity_ids") != "")
        .with_columns(pl.col("matched_entity_ids").str.split(","))
        .explode("matched_entity_ids")
        .select(id_key("matched_entity_ids").alias("x_key"), id_key("source1_entity_id").alias("true_s1"))
    )


def fold_expr(n_folds: int = 2) -> pl.Expr:
    base = pl.coalesce(pl.col("true_s1"), pl.col("x_key"))
    return (base.hash(seed=42) % n_folds).cast(pl.Int8).alias("fold")


def load_x(split: str, columns=None) -> pl.DataFrame:
    return pl.concat([load_norm(split, 2, columns), load_norm(split, 3, columns)]).with_columns(
        (pl.col("key") // 10_000_000_000).cast(pl.Int8).alias("src_x")
    )


def run(split: str, only: str = "", max_chunks: int = 0) -> None:
    out = vpath("feat")
    out.mkdir(exist_ok=True)
    s1 = load_norm(split, 1, FIELDS[:7] + ["country"])
    x = load_x(split, FIELDS + ["country"])
    if only and split == "test":
        # per-country run: keep only that country's records to bound memory
        s1 = s1.filter(pl.col("country").str.replace_all(" ", "_") == only)
        x = x.filter(pl.col("country").str.replace_all(" ", "_") == only)
    # label-free word statistics per country (distractor-word signal that transfers to unseen countries)
    wst = {str(c).replace(" ", "_"): word_stats(s1.filter(pl.col("country") == c)["name_core"],
                                                x.filter(pl.col("country") == c)["name_core"])
           for c in s1["country"].unique().to_list()}
    adr = {str(c).replace(" ", "_"): addr_drop_tokens(s1.filter(pl.col("country") == c)["addr_n"],
                                                      x.filter(pl.col("country") == c)["addr_n"])
           for c in s1["country"].unique().to_list()} if ADDR_CLEAN else {}
    for k, v in adr.items():
        print(f"{k}: {len(v)} S2/S3-only address words, e.g. {v[:12]}", flush=True)
    s1, x = s1.drop("country"), x.drop("country")
    if split == "train":
        lab = train_labels()
        xl = x.select(pl.col("key").alias("x_key")).join(lab, on="x_key", how="left").with_columns(fold_expr())
        x = x.join(xl.select(pl.col("x_key").alias("key"), "fold", "true_s1"), on="key", how="left")
        rates = {f: token_rates(x.filter(pl.col("fold") != f), x.filter(pl.col("fold") != f)["true_s1"].is_not_null())
                 for f in (0, 1)}
    else:
        tr = load_x("train", ["name_core"])
        lab = train_labels()
        rates = {None: token_rates(tr, tr["key"].is_in(lab["x_key"].implode()))}
        del tr
    for f in sorted(glob.glob(str(vpath("cand") / f"{split}_*.parquet"))):
        tag = Path(f).stem
        if only and only not in tag:
            continue
        ws = wst.get(tag[len(split) + 1:])
        ad = adr.get(tag[len(split) + 1:])
        c = add_s1_side(pl.read_parquet(f)).sort("x_key")
        rl = word_roles(c, s1, x) if WORD_ROLE else None
        if rl is not None:
            print(f"{tag}: word roles for {rl[0].height:,} words, prior {rl[1]:.3f}", flush=True)
        nk = nokeep_words(c, s1, x)
        print(f"{tag}: {nk.height} never-keep-number words, e.g. {nk['tok'].head(25).to_list()}", flush=True)
        if split == "train":
            c = c.join(x.select(pl.col("key").alias("x_key"), "fold", "true_s1"), on="x_key", how="left")
        xk = c["x_key"].to_numpy()
        # chunk boundaries aligned to X groups
        bounds = list(range(0, len(xk), CHUNK_PAIRS)) + [len(xk)]
        for i in range(1, len(bounds) - 1):
            b = bounds[i]
            while b < len(xk) and xk[b] == xk[b - 1]:
                b += 1
            bounds[i] = b
        bounds = sorted(set(bounds))
        for ci, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
            if max_chunks and ci >= max_chunks:
                break
            part = c.slice(s, e - s)
            if split == "train":
                pieces = [compute(part.filter(pl.col("fold") == fo), s1, x, rates[fo], ws, ad, rl, nk) for fo in (0, 1)]
                feat = pl.concat([p for p in pieces if p.height], how="vertical_relaxed")
                feat = feat.with_columns((pl.col("s1_key") == pl.col("true_s1")).fill_null(False).alias("label"))
            else:
                feat = compute(part, s1, x, rates[None], ws, ad, rl, nk)
            feat.write_parquet(out / f"{tag}_{ci:03d}.parquet")
            print(tag, ci, feat.height, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--max-chunks", type=int, default=0)
    ap.add_argument("--per-country", action="store_true",
                    help="process each country present in the candidate files separately (bounds memory)")
    a = ap.parse_args()
    if a.per_country:
        # countries are discovered from the data (open set), never hard-coded
        tags = sorted(Path(f).stem[len(a.split) + 1:] for f in glob.glob(str(vpath("cand") / f"{a.split}_*.parquet")))
        for t in tags:
            run(a.split, t, a.max_chunks)
    else:
        run(a.split, a.only, a.max_chunks)
