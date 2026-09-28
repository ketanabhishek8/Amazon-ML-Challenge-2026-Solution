# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Stage-2 "sibling support" features built on stage-1 pair probabilities.

The same real-world entity usually has several S2/S3 records, often carrying the very same noisy
spelling. For a pair (x, s) we look at the *other* records that stage 1 confidently assigned to s
(argmax and p >= CONF) and measure how well x agrees with them. Train uses out-of-fold stage-1
probabilities, so no record ever sees its own label.
"""
import argparse
import os
import resource

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process

from blocking import load_norm
from featurize import load_x
from io_utils import vpath

CONF = 0.5         # a sibling must be stage-1 argmax with at least this probability
MIN_P_STR = 0.01   # sibling string features only for pairs with stage-1 p >= this
S2_FEATURES = [
    "p1", "p1_gap", "p1_margin2", "p1_rank",
    "sib_n", "sib_psum", "s_n_assigned",
    "sib_name_max", "sib_ns_eq", "sib_addr_max", "sib_addr_eq", "sib_full_eq",
    # shared deviation: siblings carrying the same departure from the S1 record (copied typos etc.)
    "x_name_dev", "x_addr_dev", "sib_name_dev_eq", "sib_addr_dev_eq", "sib_name_tok_dev", "sib_addr_tok_dev",
]
# v9 layer B: cross-encoder logit on the uncertain band (crossenc.py; null outside the band), its rank and
# margin among the X record's scored candidates
CE = bool(os.environ.get("ER_CE"))
if CE:
    S2_FEATURES += ["ce_logit", "ce_rank_x", "ce_gap_x"]
# optional second cross-encoder (e.g. ER_CE2=ce12, a 12-layer model) as extra features
CE2 = os.environ.get("ER_CE2", "")
if CE2:
    S2_FEATURES += ["ce2_logit", "ce2_rank_x", "ce2_gap_x"]
CE3 = os.environ.get("ER_CE3", "")  # optional third cross-encoder (e.g. a larger model trained on a GPU)
if CE3:
    S2_FEATURES += ["ce3_logit", "ce3_rank_x", "ce3_gap_x"]
CE4 = os.environ.get("ER_CE4", "")  # optional fourth cross-encoder (e.g. multilingual-e5-large on a cloud GPU)
if CE4:
    S2_FEATURES += ["ce4_logit", "ce4_rank_x", "ce4_gap_x"]


# Stage 3 repeats the same sibling features on stage-2 probabilities; its columns get this prefix.
S3_FEATURES = ["q_" + f for f in S2_FEATURES]


def stage1_pred(split: str, from_stage: int = 1) -> pl.DataFrame:
    """Out-of-fold (train) or test probabilities of stage `from_stage`."""
    tag = os.environ.get("ER_TAG", "")
    if split == "train":
        name = f"oof{tag}.parquet" if from_stage == 1 else f"oof_s{from_stage}{tag}.parquet"
    else:
        name = f"test_pred_stage{from_stage}{tag}.parquet"
    return pl.read_parquet(vpath(name), columns=["x_key", "s1_key", "p"])


def _mem(tag):
    print(f"[mem] {tag}: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB peak", flush=True)


def build(split: str, n_buckets: int = 8, chunk: int = 20_000_000, from_stage: int = 1) -> None:
    """Memory-bounded: whole-table work touches only the per-X argmax table (~10M rows) and the plausible
    pairs (p1 >= MIN_P_STR); per-pair outputs are assembled in X-hash buckets."""
    pred = stage1_pred(split, from_stage).rename({"p": "p1"})
    # ---- per-X view of stage 1: best S1, best and second-best probability
    xv = pred.group_by("x_key").agg(
        pl.col("s1_key").sort_by("p1", descending=True).first().alias("s"),
        pl.col("p1").max().alias("pa"),
        pl.col("p1").top_k(2).min().alias("_p2"),
        pl.len().alias("_n"),
    ).with_columns(pl.when(pl.col("_n") > 1).then(pl.col("_p2")).otherwise(0.0).alias("p2")).drop("_p2", "_n")
    _mem("xv")
    assign = xv.select("x_key", "s", "pa")
    # ---- per-S1 aggregates over argmax-assigned records
    s_agg = assign.group_by("s").agg(
        (pl.col("pa") >= CONF).sum().cast(pl.Int32).alias("_nconf"),
        pl.col("pa").sum().alias("_psum"),
        (pl.col("pa") >= 0.1).sum().cast(pl.Int32).alias("s_n_assigned"),
    ).rename({"s": "s1_key"})

    _mem("s_agg")
    # ---- sibling string agreement + shared deviation (only plausible pairs)
    x = load_x(split, ["name_n", "name_ns", "addr_n", "has_addr"]).select("key", "name_n", "name_ns", "addr_n", "has_addr")
    s1 = load_norm(split, 1, ["name_n", "addr_n"]).select(pl.col("key").alias("s1_key"), pl.col("name_n").alias("s_name"),
                                                         pl.col("addr_n").alias("s_addr"))
    conf = assign.filter(pl.col("pa") >= CONF).select(pl.col("x_key").alias("x2"), pl.col("s").alias("s1_key"))
    toks = lambda c: pl.col(c).str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique()
    cand = (pred.filter(pl.col("p1") >= MIN_P_STR).select("x_key", "s1_key")
            .join(x.rename({"key": "x_key"}), on="x_key").join(s1, on="s1_key")
            .with_columns(
                (pl.col("name_n") != pl.col("s_name")).alias("x_name_dev"),
                (pl.col("has_addr") & (pl.col("addr_n") != pl.col("s_addr"))).alias("x_addr_dev"),
                toks("name_n").list.set_difference(toks("s_name")).alias("_nx"),
                toks("addr_n").list.set_difference(toks("s_addr")).alias("_ax"),
            ).drop("s_name", "s_addr"))
    _mem("cand")
    del s1
    x2 = x.rename({"key": "x2", "name_n": "name_n2", "name_ns": "name_ns2", "addr_n": "addr_n2", "has_addr": "has_addr2"})
    aggs = []
    for off in range(0, cand.height, chunk):
        c = cand.slice(off, chunk).join(conf, on="s1_key").filter(pl.col("x2") != pl.col("x_key")).join(x2, on="x2")
        both_addr = (c["has_addr"] & c["has_addr2"]).to_numpy()
        name_r = process.cpdist(c["name_n"].to_list(), c["name_n2"].to_list(), scorer=fuzz.ratio, workers=-1, dtype=np.float32) / 100
        addr_r = process.cpdist(c["addr_n"].to_list(), c["addr_n2"].to_list(), scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32) / 100
        addr_r[~both_addr] = np.nan
        c = c.with_columns(
            pl.Series("_nr", name_r), pl.Series("_ar", addr_r).fill_nan(None),
            (pl.col("name_ns") == pl.col("name_ns2")).alias("_nse"),
            ((pl.col("addr_n") == pl.col("addr_n2")) & pl.col("has_addr")).alias("_ae"),
            (pl.col("_nx").list.set_intersection(toks("name_n2")).list.len() > 0).alias("_ntd"),
            (pl.col("_ax").list.set_intersection(toks("addr_n2")).list.len() > 0).alias("_atd"),
        )
        aggs.append(c.group_by("x_key", "s1_key").agg(
            pl.col("_nr").max().alias("sib_name_max"),
            pl.col("_nse").sum().cast(pl.Int16).alias("sib_ns_eq"),
            pl.col("_ar").max().alias("sib_addr_max"),
            pl.col("_ae").sum().cast(pl.Int16).alias("sib_addr_eq"),
            (pl.col("_nse") & pl.col("_ae")).sum().cast(pl.Int16).alias("sib_full_eq"),
            (pl.col("x_name_dev") & (pl.col("name_n") == pl.col("name_n2"))).sum().cast(pl.Int16).alias("sib_name_dev_eq"),
            (pl.col("x_addr_dev") & pl.col("_ae")).sum().cast(pl.Int16).alias("sib_addr_dev_eq"),
            pl.col("_ntd").sum().cast(pl.Int16).alias("sib_name_tok_dev"),
            pl.col("_atd").sum().cast(pl.Int16).alias("sib_addr_tok_dev"),
        ))
        print(f"sibling chunk {off // chunk}: {c.height:,} comparisons", flush=True)
        del c
    del x, x2, conf
    _mem("sib loop")
    pair_dev = cand.select("x_key", "s1_key", "x_name_dev", "x_addr_dev")
    del cand
    sib = pl.concat(aggs) if aggs else pl.DataFrame(schema={"x_key": pl.Int64, "s1_key": pl.Int64})
    sib = sib.join(pair_dev, on=["x_key", "s1_key"], how="full", coalesce=True)

    _mem("sib join")
    # ---- assemble per-pair output in X-hash buckets (each X's candidates stay together)
    ce = pl.read_parquet(vpath(f"ce_{split}.parquet")) if CE else None
    ce2 = pl.read_parquet(vpath(f"{CE2}_{split}.parquet")).rename({"ce_logit": "ce2_logit"}) if CE2 else None
    ce3 = pl.read_parquet(vpath(f"{CE3}_{split}.parquet")).rename({"ce_logit": "ce3_logit"}) if CE3 else None
    ce4 = pl.read_parquet(vpath(f"{CE4}_{split}.parquet")).rename({"ce_logit": "ce4_logit"}) if CE4 else None
    parts = []
    for b in range(n_buckets):
        d = pred.filter(pl.col("x_key").hash(seed=3) % n_buckets == b)
        d = d.join(xv.rename({"s": "_sa"}), on="x_key", how="left").join(s_agg, on="s1_key", how="left")
        own = pl.col("_sa") == pl.col("s1_key")
        d = d.with_columns(
            pl.col("p1").rank("ordinal", descending=True).over("x_key").cast(pl.Int16).alias("p1_rank"),
            (pl.col("p1") - pl.col("pa")).alias("p1_gap"),
            pl.when(own).then(pl.col("p1") - pl.col("p2")).otherwise(pl.col("p1") - pl.col("pa")).alias("p1_margin2"),
            (pl.col("_nconf").fill_null(0) - (own & (pl.col("pa") >= CONF)).cast(pl.Int32)).alias("sib_n"),
            (pl.col("_psum").fill_null(0.0) - pl.when(own).then(pl.col("pa")).otherwise(0.0)).alias("sib_psum"),
            pl.col("s_n_assigned").fill_null(0),
        )
        d = d.join(sib, on=["x_key", "s1_key"], how="left")
        if ce is not None:
            d = d.join(ce, on=["x_key", "s1_key"], how="left").with_columns(
                pl.col("ce_logit").rank("ordinal", descending=True).over("x_key").cast(pl.Int16).alias("ce_rank_x"),
                (pl.col("ce_logit") - pl.col("ce_logit").max().over("x_key")).alias("ce_gap_x"))
        if ce2 is not None:
            d = d.join(ce2, on=["x_key", "s1_key"], how="left").with_columns(
                pl.col("ce2_logit").rank("ordinal", descending=True).over("x_key").cast(pl.Int16).alias("ce2_rank_x"),
                (pl.col("ce2_logit") - pl.col("ce2_logit").max().over("x_key")).alias("ce2_gap_x"))
        if ce3 is not None:
            d = d.join(ce3, on=["x_key", "s1_key"], how="left").with_columns(
                pl.col("ce3_logit").rank("ordinal", descending=True).over("x_key").cast(pl.Int16).alias("ce3_rank_x"),
                (pl.col("ce3_logit") - pl.col("ce3_logit").max().over("x_key")).alias("ce3_gap_x"))
        if ce4 is not None:
            d = d.join(ce4, on=["x_key", "s1_key"], how="left").with_columns(
                pl.col("ce4_logit").rank("ordinal", descending=True).over("x_key").cast(pl.Int16).alias("ce4_rank_x"),
                (pl.col("ce4_logit") - pl.col("ce4_logit").max().over("x_key")).alias("ce4_gap_x"))
        parts.append(d.select(["x_key", "s1_key"] + S2_FEATURES))
    _mem("buckets")
    out = pl.concat(parts).sort("x_key")
    kind = "s2feat" if from_stage == 1 else f"s{from_stage + 1}feat"
    if from_stage > 1:
        out = out.rename(dict(zip(S2_FEATURES, S3_FEATURES)))
    out.write_parquet(vpath(f"{kind}_{split}{os.environ.get('ER_TAG', '')}.parquet"))
    print(f"stage-2 features {split}: {out.height:,} pairs; string-sibling coverage "
          f"{out[out.columns[9]].is_not_null().mean():.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--from-stage", type=int, choices=[1, 2], default=1,
                    help="1: stage-2 features from stage-1 probabilities; 2: stage-3 features from stage-2 probabilities")
    a = ap.parse_args()
    build(a.split, from_stage=a.from_stage)
