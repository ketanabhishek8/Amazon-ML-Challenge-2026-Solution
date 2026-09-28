# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Pairwise features for (S2/S3 record, S1 candidate) pairs."""
import os

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler, Levenshtein

ALIAS_RE = r"\b(dba|aka|fka|formerly|nee|doing business as|known as|trading as|t a)\b"
if os.environ.get("ER_NO_TABLES"):  # ablation: no hand-written alias words
    ALIAS_RE = r"(?!)"
FIELDS = ["name_n", "name_core", "name_ns", "legal", "addr_n", "addr_alpha", "nums", "has_addr",
          "native_name", "native_addr"]
PRIOR_RATE = 0.74
RATE_M = 30.0
# v7: "clean address" similarity ignoring address words that are common in S2/S3 but (almost) absent
# from S1 of the same country (added region/department names, "po box", generator typos). Label-free.
ADDR_CLEAN = bool(os.environ.get("ER_ADDR_CLEAN"))
ADROP_S1R, ADROP_MIN_X = 0.2, 50
# v8: label-free "role" of an extra name word, per country. Among records whose top blocking candidate
# differs from them by exactly this one extra word (<= 1 missing word), the share whose house/unit
# numbers are identical to the candidate's. Words inserted to build distractors never keep the numbers
# (~0), noise words do (~0.6 in train; correlation 0.999 with the words' true match rate). It replaces
# the word-frequency features, whose values depend on the language and the size of the data.
WORD_ROLE = bool(os.environ.get("ER_WORD_ROLE"))
ROLE_M = 50.0
# v9 (the roles above shifted on test, where decoys are ~2x as frequent; they stay off). Three shift-proof
# replacements, each behind its own switch; the columns are always computed, the switches pick the model inputs.
# F1: word frequency as a share of the country's S2/S3 records instead of an absolute count (size-invariant).
WORD_RATE = bool(os.environ.get("ER_WORD_RATE"))
COMMON_RATE = 2e-5  # ~100 records at train size
# F2: binary "never keeps the number" word flag. Words inserted to build distractors never keep the S1
# house/unit numbers, so their keep rate is exactly 0 whatever the share of distractors; noise words keep
# them far above the cut-off. A flag at <= 3% is therefore stable where the continuous role was not.
NOKEEP = bool(os.environ.get("ER_NOKEEP"))
NOKEEP_MIN_N, NOKEEP_MAX = 30, 0.03
# F3: address competition within the X record's candidate list (several S1 on the same street).
ADDR_COMP = bool(os.environ.get("ER_ADDR_COMP"))


def token_rates(x: pl.DataFrame, matched: pl.Series) -> pl.DataFrame:
    """Smoothed P(record is matched | token appears in its name_core), from labelled X records."""
    t = x.select(pl.col("name_core").str.split(" ").list.unique().alias("tok"), matched.alias("m")).explode("tok")
    return (
        t.filter(pl.col("tok") != "")
        .group_by("tok")
        .agg(pl.len().alias("n"), pl.col("m").sum().alias("k"))
        .with_columns(((pl.col("k") + PRIOR_RATE * RATE_M) / (pl.col("n") + RATE_M)).cast(pl.Float32).alias("rate"))
        .select("tok", "rate")
    )


def word_stats(s1_names: pl.Series, x_names: pl.Series) -> pl.DataFrame:
    """Label-free, per-country word statistics: how often a word appears in S1 names relative to S2/S3
    names (s1r), and how common it is in S2/S3 names (xcnt). Words inserted to create distractors are
    frequent in S2/S3 but (almost) never occur in S1 names; typos are rare; harmless noise words also
    occur in S1. Works for any language, so it transfers to countries unseen in training."""
    def counts(names, col):
        return (names.str.split(" ").list.unique().explode().drop_nulls().to_frame("tok")
                .filter(pl.col("tok") != "").group_by("tok").len(col))
    c1, cx = counts(s1_names, "n1"), counts(x_names, "nx")
    n1, nx = max(len(s1_names), 1), max(len(x_names), 1)
    return (cx.join(c1, on="tok", how="left").fill_null(0)
            .with_columns((((pl.col("n1") + 1) / n1) / ((pl.col("nx") + 1) / nx)).cast(pl.Float32).alias("s1r"),
                          pl.col("nx").cast(pl.Float32).alias("xcnt"),
                          (pl.col("nx") / nx).cast(pl.Float32).alias("xrate"))
            .select("tok", "s1r", "xcnt", "xrate"))


def addr_drop_tokens(s1_addr: pl.Series, x_addr: pl.Series) -> list:
    """Address words frequent in S2/S3 but rare in S1 (same country), relative to each source's size."""
    ws = word_stats(s1_addr, x_addr)
    return ws.filter((pl.col("s1r") < ADROP_S1R) & (pl.col("xcnt") >= ADROP_MIN_X))["tok"].to_list()


def _single_extra_word(c: pl.DataFrame, s1: pl.DataFrame, x: pl.DataFrame) -> pl.DataFrame:
    """Top blocking pairs whose X name has exactly one extra word (<= 1 missing): tok, same (numbers
    identical and non-empty), both_num (both records carry numbers)."""
    toks = lambda col: pl.col(col).str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique()
    return (c.filter(pl.col("blk_rank") == 0).select("x_key", "s1_key")
            .join(x.select(pl.col("key").alias("x_key"), pl.col("name_core").alias("nx"), pl.col("nums").alias("mx")), on="x_key")
            .join(s1.select(pl.col("key").alias("s1_key"), pl.col("name_core").alias("n1"), pl.col("nums").alias("m1")), on="s1_key")
            .with_columns(toks("nx").list.set_difference(toks("n1")).alias("_e"), toks("n1").list.set_difference(toks("nx")).alias("_m"))
            .filter((pl.col("_e").list.len() == 1) & (pl.col("_m").list.len() <= 1))
            .select(pl.col("_e").list.first().alias("tok"), ((pl.col("mx") != "") & (pl.col("mx") == pl.col("m1"))).alias("same"),
                    ((pl.col("mx") != "") & (pl.col("m1") != "")).alias("both_num")))


def nokeep_words(c: pl.DataFrame, s1: pl.DataFrame, x: pl.DataFrame) -> pl.DataFrame:
    """Label-free, per country and split: extra name words that (almost) never keep the S1 numbers."""
    d = _single_extra_word(c, s1, x).filter(pl.col("both_num"))
    return (d.group_by("tok").agg(pl.len().alias("n"), pl.col("same").sum().alias("k"))
            .filter((pl.col("n") >= NOKEEP_MIN_N) & (pl.col("k") <= NOKEEP_MAX * pl.col("n")))
            .sort("n", descending=True).select("tok", "n", "k"))


def word_roles(c: pl.DataFrame, s1: pl.DataFrame, x: pl.DataFrame):
    """c: one country's candidates (x_key, s1_key, blk_rank); s1 / x: normalized tables with key,
    name_core, nums. Returns (table tok -> role, prior role for unseen words)."""
    d = _single_extra_word(c, s1, x).select("tok", "same")
    prior = float(d["same"].mean()) if d.height else 0.0
    t = d.group_by("tok").agg(pl.len().alias("n"), pl.col("same").sum().alias("k")).select(
        "tok", ((pl.col("k") + ROLE_M * prior) / (pl.col("n") + ROLE_M)).cast(pl.Float32).alias("role"))
    return t, prior


def add_s1_side(c: pl.DataFrame) -> pl.DataFrame:
    """S1-side competition counts; must run on the full candidate table of a country (before chunking)."""
    return c.with_columns(
        (pl.col("blk_rank") == 0).cast(pl.Int32).sum().over("s1_key").alias("s1_n_top1"),
        pl.len().over("s1_key").cast(pl.Int32).alias("s1_n_cand"),
    )


def _cp(a, b, scorer, **kw):
    return process.cpdist(a, b, scorer=scorer, workers=-1, dtype=np.float32, **kw) / (100.0 if scorer is not JaroWinkler.normalized_similarity else 1.0)


def compute(c: pl.DataFrame, s1: pl.DataFrame, x: pl.DataFrame, rates: pl.DataFrame,
            wstats: pl.DataFrame = None, adrop: list = None, roles=None, nokeep: pl.DataFrame = None) -> pl.DataFrame:
    """c: candidate pairs (x_key, s1_key, blk_score, blk_rank, cos_name, cos_addr).
    s1 / x: normalized tables with `key`. Returns c with feature columns appended."""
    ck = c["x_key"].unique().implode()
    x = x.filter(pl.col("key").is_in(ck))
    s1 = s1.filter(pl.col("key").is_in(c["s1_key"].unique().implode()))
    sx = x.select(["key", "src_x"] + FIELDS).rename({f: f + "_x" for f in FIELDS} | {"key": "x_key"})
    ss = s1.select(["key"] + FIELDS[:7]).rename({f: f + "_1" for f in FIELDS[:7]} | {"key": "s1_key"})
    d = c.join(sx, on="x_key", how="left").join(ss, on="s1_key", how="left")

    # ---- string similarities (rapidfuzz, multithreaded C++)
    nx, n1 = d["name_core_x"].to_list(), d["name_core_1"].to_list()
    feats = {
        "nc_ratio": _cp(nx, n1, fuzz.ratio),
        "nc_tset": _cp(nx, n1, fuzz.token_set_ratio),
        "nc_tsort": _cp(nx, n1, fuzz.token_sort_ratio),
        "nc_partial": _cp(nx, n1, fuzz.partial_ratio),
        "nc_jw": _cp(nx, n1, JaroWinkler.normalized_similarity),
        "nn_ratio": _cp(d["name_n_x"].to_list(), d["name_n_1"].to_list(), fuzz.ratio),
        "ns_ratio": _cp(d["name_ns_x"].to_list(), d["name_ns_1"].to_list(), fuzz.ratio),
        "ns_partial": _cp(d["name_ns_x"].to_list(), d["name_ns_1"].to_list(), fuzz.partial_ratio),
    }
    ax, a1 = d["addr_n_x"].to_list(), d["addr_n_1"].to_list()
    feats |= {
        "ad_ratio": _cp(ax, a1, fuzz.ratio),
        "ad_tset": _cp(ax, a1, fuzz.token_set_ratio),
        "ad_tsort": _cp(ax, a1, fuzz.token_sort_ratio),
        "ad_partial": _cp(ax, a1, fuzz.partial_ratio),
        "aa_tset": _cp(d["addr_alpha_x"].to_list(), d["addr_alpha_1"].to_list(), fuzz.token_set_ratio),
    }
    d = d.with_columns([pl.Series(k, v) for k, v in feats.items()])
    addr_cols = ["ad_ratio", "ad_tset", "ad_tsort", "ad_partial", "aa_tset", "cos_addr"]
    if ADDR_CLEAN:
        adrop = adrop or []
        clean = lambda col: (pl.col(col).str.split(" ")
                             .list.eval(pl.element().filter(~pl.element().is_in(adrop) & (pl.element() != ""))))
        d = d.with_columns(clean("addr_n_x").list.join(" ").alias("_acx"), clean("addr_n_1").list.join(" ").alias("_ac1"),
                           pl.col("addr_n_x").str.split(" ").list.eval(pl.element().is_in(adrop)).list.sum()
                           .cast(pl.Int16).alias("adc_n_xonly"))
        acx, ac1 = d["_acx"].to_list(), d["_ac1"].to_list()
        d = d.with_columns(pl.Series("adc_tset", _cp(acx, ac1, fuzz.token_set_ratio)),
                           pl.Series("adc_ratio", _cp(acx, ac1, fuzz.ratio)))
        addr_cols += ["adc_tset", "adc_ratio"]
    no_addr = ~pl.col("has_addr_x")
    d = d.with_columns([pl.when(no_addr).then(None).otherwise(pl.col(k)).alias(k) for k in addr_cols])

    # ---- token set features (polars list set ops)
    tx = pl.col("name_core_x").str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique()
    t1 = pl.col("name_core_1").str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique()
    gx = pl.col("nums_x").str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    g1 = pl.col("nums_1").str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    lx = pl.col("legal_x").str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    l1 = pl.col("legal_1").str.split(" ").list.eval(pl.element().filter(pl.element() != ""))
    d = d.with_columns(tx.alias("_tx"), t1.alias("_t1"), gx.alias("_gx"), g1.alias("_g1"), lx.alias("_lx"), l1.alias("_l1"))
    d = d.with_columns(
        pl.col("_tx").list.len().alias("ntok_x"),
        pl.col("_t1").list.len().alias("ntok_1"),
        pl.col("_tx").list.set_intersection("_t1").list.len().alias("ntok_common"),
        pl.col("_tx").list.set_difference("_t1").alias("_extra_x"),
        pl.col("_t1").list.set_difference("_tx").list.len().alias("ntok_miss_1"),
        pl.col("_gx").list.len().alias("nnum_x"),
        pl.col("_g1").list.len().alias("nnum_1"),
        pl.col("_gx").list.set_intersection("_g1").list.len().alias("nnum_common"),
        pl.col("_lx").list.len().alias("nlegal_x"),
        pl.col("_l1").list.len().alias("nlegal_1"),
        pl.col("_lx").list.set_intersection("_l1").list.len().alias("nlegal_common"),
        pl.col("name_n_x").str.contains(ALIAS_RE).alias("alias_x"),
        (pl.col("name_core_x") == pl.col("name_core_1")).alias("core_eq"),
        (pl.col("name_ns_x") == pl.col("name_ns_1")).alias("ns_eq"),
        (pl.col("addr_n_x") == pl.col("addr_n_1")).alias("addr_eq"),
    )
    d = d.with_columns(
        pl.col("_extra_x").list.len().alias("ntok_extra_x"),
        (pl.col("nnum_common") / pl.max_horizontal(pl.col("nnum_x"), 1)).alias("num_frac_x"),
        (pl.col("nnum_common") / pl.max_horizontal(pl.col("nnum_1"), 1)).alias("num_frac_1"),
        ((pl.col("nnum_x") > 0) & (pl.col("nnum_common") == 0)).alias("num_conflict"),
        ((pl.col("nlegal_x") > 0) & (pl.col("nlegal_common") == 0)).alias("legal_conflict"),
    )
    # ---- fuzzy house/unit numbers: true matches often have a perturbed number (208 vs 2084, 6127 vs 4127)
    npairs = (d.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("_rn"), "_gx", "_g1")
              .explode("_gx").drop_nulls("_gx").explode("_g1").drop_nulls("_g1"))
    if npairs.height:
        a, b = npairs["_gx"].to_list(), npairs["_g1"].to_list()
        npairs = npairs.with_columns(
            pl.Series("_nr", process.cpdist(a, b, scorer=fuzz.ratio, workers=-1, dtype=np.float32) / 100),
            pl.Series("_nl", process.cpdist(a, b, scorer=Levenshtein.distance, workers=-1, dtype=np.int32)),
            ((pl.col("_gx") != pl.col("_g1"))
             & (pl.min_horizontal(pl.col("_gx").str.len_chars(), pl.col("_g1").str.len_chars()) >= 2)
             & (pl.col("_gx").str.contains(pl.col("_g1"), literal=True)
                | pl.col("_g1").str.contains(pl.col("_gx"), literal=True))).alias("_nc"),
        )
        nagg = npairs.group_by("_rn").agg(
            pl.col("_nr").max().alias("num_best_ratio"),
            pl.col("_nl").min().clip(upper_bound=5).cast(pl.Int8).alias("num_min_lev"),
            pl.col("_nc").any().alias("num_contain"),
        )
        d = d.with_columns(pl.int_range(pl.len(), dtype=pl.UInt32).alias("_rn")).join(nagg, on="_rn", how="left").drop("_rn")
    else:
        d = d.with_columns(pl.lit(None, pl.Float32).alias("num_best_ratio"), pl.lit(None, pl.Int8).alias("num_min_lev"),
                           pl.lit(None, pl.Boolean).alias("num_contain"))

    # ---- extra-token match rate (distractor-word signal)
    ex = d.select(pl.int_range(pl.len()).alias("_r"), pl.col("_extra_x").alias("tok")).explode("tok").drop_nulls("tok")
    ex = ex.join(rates, on="tok", how="left").with_columns(pl.col("rate").fill_null(PRIOR_RATE))
    if wstats is None:
        wstats = pl.DataFrame(schema={"tok": pl.String, "s1r": pl.Float32, "xcnt": pl.Float32, "xrate": pl.Float32})
    ex = ex.join(wstats, on="tok", how="left").with_columns(pl.col("xcnt").fill_null(0.0), pl.col("xrate").fill_null(0.0))
    nk = (nokeep if nokeep is not None else pl.DataFrame(schema={"tok": pl.String})).select("tok").unique()
    ex = ex.join(nk.with_columns(pl.lit(True).alias("nokeep")), on="tok", how="left").with_columns(pl.col("nokeep").fill_null(False))
    role_aggs = []
    if WORD_ROLE:
        rt, prior = roles if roles is not None else (pl.DataFrame(schema={"tok": pl.String, "role": pl.Float32}), 0.0)
        ex = ex.join(rt, on="tok", how="left").with_columns(pl.col("role").fill_null(prior))
        role_aggs = [pl.col("role").min().alias("ex_role_min"), pl.col("role").max().alias("ex_role_max")]
    ex = ex.group_by("_r").agg(
        pl.col("rate").min().alias("extra_rate_min"), pl.col("rate").mean().alias("extra_rate_mean"),
        pl.col("s1r").sort_by("xcnt", descending=True).first().alias("ex_word_s1r"),
        pl.col("xcnt").max().log1p().alias("ex_word_lxcnt"),
        pl.col("s1r").filter(pl.col("xcnt") >= 100).min().alias("ex_s1r_min_common"),
        (pl.col("xrate").max() + 1e-9).log().cast(pl.Float32).alias("ex_word_lrate"),
        pl.col("s1r").filter(pl.col("xrate") >= COMMON_RATE).min().alias("ex_s1r_min_common_r"),
        pl.col("nokeep").any().cast(pl.Int8).alias("ex_nokeep"),
        *role_aggs,
    )
    d = d.with_row_index("_r").join(ex.with_columns(pl.col("_r").cast(pl.UInt32)), on="_r", how="left")

    # ---- competition features within the X record's candidate list
    grp = "x_key"
    comp = ["blk_score", "cos_name", "nc_tset", "nc_ratio", "ad_tset", "num_frac_1"] + (["adc_tset"] if ADDR_CLEAN else [])
    d = d.with_columns(
        [(pl.col(f) - pl.col(f).max().over(grp)).alias(f"{f}_gap") for f in comp]
        + [pl.len().over(grp).alias("n_cand")]
    )
    d = d.with_columns(
        pl.when(pl.len().over(grp) > 1)
        .then(pl.col("blk_score") - pl.col("blk_score").top_k(2).min().over(grp))
        .otherwise(1.0).alias("blk_margin2"),
    )
    # F3: exact street+number hits among the X record's candidates, and the address margin to the runner-up
    hit = ((pl.col("nnum_common") >= 1) & (pl.col("aa_tset") >= 0.8)).fill_null(False)
    d = d.with_columns(hit.cast(pl.Int16).sum().over(grp).alias("n_addr_hit"), hit.alias("_hit"))
    d = d.with_columns(
        (pl.col("_hit") & (pl.col("n_addr_hit") == 1)).cast(pl.Int8).alias("addr_hit_uniq"),
        pl.when(pl.len().over(grp) > 1)
        .then(pl.col("ad_tset") - pl.col("ad_tset").top_k(2).min().over(grp))
        .otherwise(pl.when(pl.col("ad_tset").is_not_null()).then(1.0)).alias("ad_margin2"),
    )
    drop = [c for c in d.columns if c.startswith("_") or c.endswith("_x") and c[:-2] in FIELDS or c.endswith("_1") and c[:-2] in FIELDS]
    keep_flags = ["has_addr_x", "native_name_x", "native_addr_x"]
    d = d.drop([c for c in drop if c not in keep_flags])
    return d


FEATURES = [
    "blk_score", "blk_rank", "cos_name", "cos_addr",
    "nc_ratio", "nc_tset", "nc_tsort", "nc_partial", "nc_jw", "nn_ratio", "ns_ratio", "ns_partial",
    "ad_ratio", "ad_tset", "ad_tsort", "ad_partial", "aa_tset",
    "ntok_x", "ntok_1", "ntok_common", "ntok_miss_1", "ntok_extra_x",
    "nnum_x", "nnum_1", "nnum_common", "num_frac_x", "num_frac_1", "num_conflict",
    "num_best_ratio", "num_min_lev", "num_contain",
    "nlegal_x", "nlegal_1", "nlegal_common", "legal_conflict",
    "alias_x", "core_eq", "ns_eq", "addr_eq", "extra_rate_min", "extra_rate_mean",
    "ex_word_s1r", "ex_word_lxcnt", "ex_s1r_min_common",
    "blk_score_gap", "cos_name_gap", "nc_tset_gap", "nc_ratio_gap", "ad_tset_gap", "num_frac_1_gap",
    "n_cand", "blk_margin2", "s1_n_top1", "s1_n_cand",
    "has_addr_x", "native_name_x", "native_addr_x", "src_x",
]
if ADDR_CLEAN:
    FEATURES += ["adc_tset", "adc_ratio", "adc_n_xonly", "adc_tset_gap"]
if WORD_ROLE:
    FEATURES = [f for f in FEATURES if f not in ("ex_word_lxcnt", "ex_s1r_min_common")] + ["ex_role_min", "ex_role_max"]
if WORD_RATE:
    FEATURES = [{"ex_word_lxcnt": "ex_word_lrate", "ex_s1r_min_common": "ex_s1r_min_common_r"}.get(f, f) for f in FEATURES]
if NOKEEP:
    FEATURES += ["ex_nokeep"]
if ADDR_COMP:
    FEATURES += ["n_addr_hit", "addr_hit_uniq", "ad_margin2"]
