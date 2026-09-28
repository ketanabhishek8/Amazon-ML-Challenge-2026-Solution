# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Candidate generation: for each S2/S3 record, top-K S1 records of the same country.

A record is represented by a hashed TF-IDF vector of [name char 3-grams (spaceless name) | address
word 1-2 grams], each half L2-normalised and weighted 0.5. Retrieval uses only features with
df <= PRUNE_DF in the S1 index (fast sparse_dot_topn search, RETRIEVE_K per record); the retrieved
candidates are then reranked by the exact full cosine, adding back the frequent-feature part.
"""
import argparse
import os

import numba
import numpy as np
import polars as pl
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from sparse_dot_topn import sp_matmul_topn

from io_utils import vpath, work_dir

NF = 2 ** 20
IDF_CAP_DF = 20000
PRUNE_DF = 5000
TOP_K = 10
RETRIEVE_K = 200
MIN_SCORE = 0.05
# Relative-score pruning (meta-blocking): keep a candidate only if its blocking score is at least
# REL_MIN x the best score of the same S2/S3 record. Cuts the candidate set ~6x while keeping >99.8%
# of the true links that are in the top-k (measured on train). 0 disables it.
REL_MIN = float(os.environ.get("ER_REL_MIN", "0"))
# Extra candidate sources added after pruning (blocking v2, `--augment-from`):
# - address-anchored: top ADDR_K S1 by address-only cosine (>= ADDR_MIN); recovers records whose name is
#   a different trade name but whose address matches (the name+address score ranks them too low);
# - exact name keys: every S1 with the identical spaceless name / identical sorted token set, when at
#   most NAME_KEY_MAX S1 share it; recovers generic names whose name vector is empty after the IDF cap.
ADDR_K = int(os.environ.get("ER_ADDR_K", "2"))
ADDR_MIN = float(os.environ.get("ER_ADDR_MIN", "0.6"))
ADDR_RETRIEVE_K = 50
NAME_KEY_MAX = int(os.environ.get("ER_NAME_KEY_MAX", "3"))
N_JOBS = 10


def id_key(col: str = "id") -> pl.Expr:
    """S1-123 -> 1_0000000123 etc.; unique int64 across sources."""
    return (
        pl.col(col).str.slice(1, 1).cast(pl.Int64) * 10_000_000_000
        + pl.col(col).str.slice(3).cast(pl.Int64)
    )


def load_norm(split: str, src: int, columns=None) -> pl.DataFrame:
    cols = None if columns is None else ["id"] + [c for c in columns if c not in ("id", "key")]
    df = pl.read_parquet(vpath("norm") / f"{split}_s{src}.parquet", columns=cols)
    return df.with_columns(id_key().alias("key")).drop("id" if columns is not None and "id" not in columns else [])


def _hash(strs, analyzer, ngram):
    hv = HashingVectorizer(
        analyzer=analyzer, ngram_range=ngram, n_features=NF, alternate_sign=False, norm=None,
        lowercase=False, dtype=np.float32, token_pattern=r"\S+",
    )
    chunks = np.array_split(np.asarray(strs, dtype=object), N_JOBS * 4)
    return sp.vstack(Parallel(n_jobs=N_JOBS)(delayed(hv.transform)(c) for c in chunks)).tocsr()


def _idf_weigh(B, A):
    df = np.bincount(B.indices, minlength=NF)
    w = (np.log((1 + B.shape[0]) / (1 + df)) + 1).astype(np.float32)
    w[df > IDF_CAP_DF] = 0
    D = sp.diags(w)
    return normalize(B @ D).astype(np.float32), normalize(A @ D).astype(np.float32)


def name_str(df: pl.DataFrame) -> list:
    s = pl.when(pl.col("name_ns") != "").then(pl.col("name_ns")).otherwise(pl.col("name_n").str.replace_all(" ", ""))
    return df.select(pl.lit(" ") + s + pl.lit(" ")).to_series().to_list()


def build_vectors(s1: pl.DataFrame, x: pl.DataFrame):
    """Returns full combined vectors split into a pruned (rare-feature) part used for retrieval and a
    frequent-feature remainder used for exact reranking, plus the per-field vectors."""
    Bn, An = _idf_weigh(_hash(name_str(s1), "char", (3, 3)), _hash(name_str(x), "char", (3, 3)))
    Ba, Aa = _idf_weigh(_hash(s1["addr_n"].to_list(), "word", (1, 2)), _hash(x["addr_n"].to_list(), "word", (1, 2)))
    h = np.float32(np.sqrt(0.5))
    B = normalize(sp.hstack([Bn * h, Ba * h]).tocsr())
    A = normalize(sp.hstack([An * h, Aa * h]).tocsr())
    keep = (np.bincount(B.indices, minlength=B.shape[1]) <= PRUNE_DF).astype(np.float32)
    parts = []
    for M in (B, A):
        for mask in (keep, 1 - keep):
            P = (M @ sp.diags(mask)).tocsr()
            P.eliminate_zeros()
            P.sort_indices()
            parts.append(P)
    Bp, Bf, Ap, Af = parts
    for M in (Bn, An, Ba, Aa):
        M.sort_indices()
    return Bp, Bf, Ap, Af, (Bn, An, Ba, Aa)


@numba.njit(parallel=True, cache=True)
def _pair_dots(a_ptr, a_idx, a_val, b_ptr, b_idx, b_val, ai, bj, out):
    for t in numba.prange(ai.shape[0]):
        p, pe = a_ptr[ai[t]], a_ptr[ai[t] + 1]
        q, qe = b_ptr[bj[t]], b_ptr[bj[t] + 1]
        acc = 0.0
        while p < pe and q < qe:
            u, v = a_idx[p], b_idx[q]
            if u == v:
                acc += a_val[p] * b_val[q]
                p += 1
                q += 1
            elif u < v:
                p += 1
            else:
                q += 1
        out[t] = acc


def pair_dots(A, B, ai, bj) -> np.ndarray:
    """Dot products A[ai[t]] . B[bj[t]] for CSR matrices with sorted indices."""
    out = np.empty(len(ai), dtype=np.float32)
    _pair_dots(A.indptr, A.indices, A.data, B.indptr, B.indices, B.data,
               np.ascontiguousarray(ai, dtype=np.int64), np.ascontiguousarray(bj, dtype=np.int64), out)
    return out


def block_country(s1: pl.DataFrame, x: pl.DataFrame, k: int = TOP_K) -> pl.DataFrame:
    """Retrieve RETRIEVE_K candidates on the pruned vectors, rerank them by the exact full cosine
    (pruned part + frequent-feature part) and keep the top k."""
    Bp, Bf, Ap, Af, (Bn, An, Ba, Aa) = build_vectors(s1, x)
    BpT = Bp.T.tocsr()
    xi_all, sj_all, sc_all, rk_all = [], [], [], []
    step = 200_000
    for s in range(0, Ap.shape[0], step):
        M = sp_matmul_topn(Ap[s : s + step], BpT, top_n=RETRIEVE_K, threshold=None, sort=False, n_threads=N_JOBS).tocsr()
        lens = np.diff(M.indptr)
        xi = np.repeat(np.arange(s, s + M.shape[0]), lens)
        sj = M.indices.astype(np.int64)
        full = M.data.astype(np.float32) + pair_dots(Af, Bf, xi, sj)
        # top-k per query row by full score
        order = np.lexsort((-full, xi))
        xi, sj, full = xi[order], sj[order], full[order]
        starts = np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens)
        rank = np.arange(len(xi)) - starts
        best = full[starts]
        sel = (rank < k) & (full >= MIN_SCORE) & (full >= REL_MIN * best)
        xi_all.append(xi[sel])
        sj_all.append(sj[sel])
        sc_all.append(full[sel])
        rk_all.append(rank[sel].astype(np.int16))
    xi, sj = np.concatenate(xi_all), np.concatenate(sj_all)
    return pl.DataFrame({
        "x_key": x["key"].to_numpy()[xi],
        "s1_key": s1["key"].to_numpy()[sj],
        "blk_score": np.concatenate(sc_all),
        "blk_rank": np.concatenate(rk_all),
        "cos_name": pair_dots(An, Bn, xi, sj),
        "cos_addr": pair_dots(Aa, Ba, xi, sj),
    })


def prune(c: pl.DataFrame, rel_min: float = REL_MIN) -> pl.DataFrame:
    """Same relative-score rule as in block_country, applied to an existing candidate table."""
    return c.filter(pl.col("blk_score") >= rel_min * pl.col("blk_score").max().over("x_key"))


def prune_from(split: str, src_ver: str) -> None:
    """Write this version's candidates by pruning another version's top-k candidates (no re-blocking)."""
    out = vpath("cand")
    out.mkdir(exist_ok=True)
    src = work_dir() / f"{src_ver}cand"
    for f in sorted(src.glob(f"{split}_*.parquet")):
        c = pl.read_parquet(f)
        p = prune(c)
        p.write_parquet(out / f.name)
        print(f"{f.stem}: {c.height:,} -> {p.height:,} pairs (rel_min={REL_MIN})", flush=True)


def _rare(M, keep):
    P = (M @ sp.diags(keep)).tocsr()
    P.eliminate_zeros()
    P.sort_indices()
    return P


def _name_key_pairs(s1: pl.DataFrame, x: pl.DataFrame) -> pl.DataFrame:
    """(xi, sj) row-index pairs whose exact name key matches, for keys shared by <= NAME_KEY_MAX S1."""
    toks = lambda c: pl.col(c).str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique().list.sort().list.join(" ")
    out = []
    for key in (pl.col("name_ns"), toks("name_core")):
        k1 = s1.select(pl.int_range(pl.len(), dtype=pl.Int64).alias("sj"), key.alias("k")).filter(pl.col("k") != "")
        k1 = k1.filter(pl.len().over("k") <= NAME_KEY_MAX)
        kx = x.select(pl.int_range(pl.len(), dtype=pl.Int64).alias("xi"), key.alias("k")).filter(pl.col("k") != "")
        out.append(kx.join(k1, on="k").select("xi", "sj"))
    return pl.concat(out).unique()


def extra_candidates(s1: pl.DataFrame, x: pl.DataFrame) -> pl.DataFrame:
    """Address-anchored and exact-name-key candidates for one country, with the same score columns as
    block_country (blk_score = exact full cosine of the combined vectors, cos_name, cos_addr)."""
    Bp, Bf, Ap, Af, (Bn, An, Ba, Aa) = build_vectors(s1, x)
    parts = [_name_key_pairs(s1, x)] if NAME_KEY_MAX > 0 else []
    if ADDR_K > 0:
        # retrieval on the rare address features, exact rerank on the full address cosine
        keep = (np.bincount(Ba.indices, minlength=Ba.shape[1]) <= PRUNE_DF).astype(np.float32)
        BaT, Aap = _rare(Ba, keep).T.tocsr(), _rare(Aa, keep)
        step = 200_000
        for s in range(0, Aap.shape[0], step):
            M = sp_matmul_topn(Aap[s : s + step], BaT, top_n=ADDR_RETRIEVE_K, threshold=None, sort=False, n_threads=N_JOBS).tocsr()
            lens = np.diff(M.indptr)
            xi = np.repeat(np.arange(s, s + M.shape[0]), lens)
            sj = M.indices.astype(np.int64)
            ca = pair_dots(Aa, Ba, xi, sj)
            order = np.lexsort((-ca, xi))
            xi, sj, ca = xi[order], sj[order], ca[order]
            rank = np.arange(len(xi)) - np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens)
            sel = (rank < ADDR_K) & (ca >= ADDR_MIN)
            parts.append(pl.DataFrame({"xi": xi[sel], "sj": sj[sel]}))
    if not parts:
        return pl.DataFrame(schema={"x_key": pl.Int64, "s1_key": pl.Int64, "blk_score": pl.Float32,
                                    "cos_name": pl.Float32, "cos_addr": pl.Float32})
    p = pl.concat(parts).unique()
    xi, sj = p["xi"].to_numpy(), p["sj"].to_numpy()
    return pl.DataFrame({
        "x_key": x["key"].to_numpy()[xi],
        "s1_key": s1["key"].to_numpy()[sj],
        "blk_score": pair_dots(Ap, Bp, xi, sj) + pair_dots(Af, Bf, xi, sj),
        "cos_name": pair_dots(An, Bn, xi, sj),
        "cos_addr": pair_dots(Aa, Ba, xi, sj),
    })


def merge_candidates(base: pl.DataFrame, extra: pl.DataFrame) -> pl.DataFrame:
    """Union of the pruned main candidates and the extra sources; blk_rank re-derived per X from blk_score."""
    new = extra.join(base.select("x_key", "s1_key"), on=["x_key", "s1_key"], how="anti")
    c = pl.concat([base.drop("blk_rank"), new.select(base.drop("blk_rank").columns)], how="vertical_relaxed")
    return c.with_columns(
        (pl.col("blk_score").rank("ordinal", descending=True).over("x_key") - 1).cast(pl.Int16).alias("blk_rank")
    ).select(base.columns)


def augment_from(split: str, src_ver: str) -> None:
    """This version's candidates = another version's (pruned) candidates + the extra sources."""
    out = vpath("cand")
    out.mkdir(exist_ok=True)
    src = work_dir() / f"{src_ver}cand"
    s1_all = load_norm(split, 1)
    x_all = pl.concat([load_norm(split, 2), load_norm(split, 3)])
    for country in sorted(s1_all["country"].unique().to_list()):
        tag = country.replace(" ", "_")
        f = src / f"{split}_{tag}.parquet"
        s1 = s1_all.filter(pl.col("country") == country)
        x = x_all.filter(pl.col("country") == country)
        if not f.exists() or x.height == 0 or s1.height == 0:
            continue
        base = pl.read_parquet(f)
        extra = extra_candidates(s1, x)
        c = merge_candidates(base, extra)
        c.write_parquet(out / f.name)
        print(f"{split} {country}: base {base.height:,} + extra sources {extra.height:,} -> {c.height:,} pairs "
              f"({c.height / s1.height:.2f} per S1)", flush=True)


def run(split: str, k: int = TOP_K, x_frac: float = 1.0, seed: int = 0) -> None:
    out = vpath("cand")
    out.mkdir(exist_ok=True)
    s1_all = load_norm(split, 1)
    x_all = pl.concat([load_norm(split, 2), load_norm(split, 3)])
    if x_frac < 1.0:
        x_all = x_all.sample(fraction=x_frac, seed=seed)
    for country in sorted(s1_all["country"].unique().to_list()):
        s1 = s1_all.filter(pl.col("country") == country)
        x = x_all.filter(pl.col("country") == country)
        if x.height == 0 or s1.height == 0:
            continue
        c = block_country(s1, x, k)
        tag = country.replace(" ", "_")
        c.write_parquet(out / f"{split}_{tag}.parquet")
        print(f"{split} {country}: S1={s1.height:,} X={x.height:,} pairs={c.height:,}", flush=True)
    # X records whose country has no S1 entity simply get no candidates.


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--x-frac", type=float, default=1.0)
    ap.add_argument("--prune-from", default="", help="version prefix (e.g. v6_) whose candidates to prune instead of re-blocking")
    ap.add_argument("--augment-from", default="", help="version prefix (e.g. v7_) whose pruned candidates get the extra sources added")
    ap.add_argument("--augment", action="store_true", help="add the extra sources to this run's own candidates (in place)")
    a = ap.parse_args()
    if a.augment:
        augment_from(a.split, os.environ.get("ER_VER", ""))
    elif a.augment_from:
        augment_from(a.split, a.augment_from)
    elif a.prune_from:
        prune_from(a.split, a.prune_from)
    else:
        run(a.split, a.k, a.x_frac)
