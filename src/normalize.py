# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Record normalization: script transliteration, name/legal-form split, address canonicalization.

Native-script (Indic) text is mapped to Latin using a dictionary *learned from matched training
pairs* (name tokens and whole address components), falling back to `anyascii`.
"""
import argparse
import json
import os
import re

import polars as pl
from anyascii import anyascii
from rapidfuzz import fuzz

from io_utils import vpath, work_dir

# ----------------------------------------------------------------------------- dictionaries
LEGAL = {
    "private": "pvt", "pvt": "pvt", "pte": "pvt",
    "limited": "ltd", "ltd": "ltd",
    "llp": "llp", "llc": "llc", "pllc": "llc", "lp": "lp", "plc": "plc", "opc": "opc",
    "inc": "inc", "incorporated": "inc",
    "corp": "corp", "corporation": "corp",
    "co": "co", "company": "co", "cie": "co", "compagnie": "co",
    "sarl": "sarl", "sas": "sas", "sasu": "sasu", "sa": "sa", "eurl": "eurl", "ei": "ei",
    "snc": "snc", "sci": "sci", "scop": "scop", "gmbh": "gmbh",
}
NAME_DROP = {"m", "s", "ms", "mr", "mrs", "smt", "sri", "shri", "the", "and", "of", "de", "des", "du", "la", "le", "les",
             "et", "www", "com", "net", "org"}

US_STATES = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca",
    "colorado": "co", "connecticut": "ct", "delaware": "de", "florida": "fl", "georgia": "ga",
    "hawaii": "hi", "idaho": "id", "illinois": "il", "indiana": "in", "iowa": "ia", "kansas": "ks",
    "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md", "massachusetts": "ma",
    "michigan": "mi", "minnesota": "mn", "mississippi": "ms", "missouri": "mo", "montana": "mt",
    "nebraska": "ne", "nevada": "nv", "new hampshire": "nh", "new jersey": "nj", "new mexico": "nm",
    "new york": "ny", "north carolina": "nc", "north dakota": "nd", "ohio": "oh", "oklahoma": "ok",
    "oregon": "or", "pennsylvania": "pa", "rhode island": "ri", "south carolina": "sc",
    "south dakota": "sd", "tennessee": "tn", "texas": "tx", "utah": "ut", "vermont": "vt",
    "virginia": "va", "washington": "wa", "west virginia": "wv", "wisconsin": "wi", "wyoming": "wy",
    "district of columbia": "dc",
}
IN_STATES = {
    "andhra pradesh": "ap", "arunachal pradesh": "ar", "assam": "as", "bihar": "br",
    "chhattisgarh": "cg", "goa": "ga", "gujarat": "gj", "haryana": "hr", "himachal pradesh": "hp",
    "jharkhand": "jh", "karnataka": "ka", "kerala": "kl", "madhya pradesh": "mp",
    "maharashtra": "mh", "manipur": "mn", "meghalaya": "ml", "mizoram": "mz", "nagaland": "nl",
    "odisha": "od", "orissa": "od", "punjab": "pb", "rajasthan": "rj", "sikkim": "sk",
    "tamil nadu": "tn", "tamilnadu": "tn", "telangana": "ts", "tripura": "tr", "uttar pradesh": "up",
    "uttarakhand": "uk", "uttaranchal": "uk", "west bengal": "wb", "delhi": "dl", "new delhi": "dl nd",
    "jammu and kashmir": "jk", "jammu & kashmir": "jk", "ladakh": "la", "puducherry": "py",
    "pondicherry": "py", "chandigarh": "ch",
}
ADDR_ABBR = {
    "street": "st", "str": "st", "saint": "st", "road": "rd", "avenue": "ave", "av": "ave",
    "boulevard": "blvd", "bd": "blvd", "boul": "blvd", "drive": "dr", "lane": "ln", "court": "ct",
    "terrace": "ter", "place": "pl", "trail": "trl", "circle": "cir", "highway": "hwy",
    "parkway": "pkwy", "square": "sq", "heights": "hts", "mount": "mt", "point": "pt",
    "center": "ctr", "centre": "ctr", "apartment": "apt", "appt": "apt", "suite": "ste",
    "building": "bldg", "floor": "fl", "flr": "fl", "north": "n", "south": "s", "east": "e",
    "west": "w", "room": "rm", "nr": "near", "opposite": "opp", "sec": "sector", "blk": "block",
    "r": "rue", "impasse": "imp", "allee": "all", "route": "rte", "chemin": "ch", "chem": "ch",
    "cours": "crs", "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5",
    "sixth": "6", "seventh": "7", "eighth": "8", "ninth": "9", "tenth": "10",
}
ADDR_DROP = {"no", "nos", "number", "door", "hno", "null", "the", "of", "city"}

INDIC_RE = r"[ऀ-෿]"

# Ablation switch: ER_NO_TABLES=1 disables every hand-written table above (legal forms, stop/honorific
# words, US/Indian state codes, address abbreviations and filler words), leaving only generic cleaning,
# the learned script map and the anyascii fallback.
if os.environ.get("ER_NO_TABLES"):
    LEGAL, NAME_DROP, US_STATES, IN_STATES, ADDR_ABBR, ADDR_DROP = {}, set(), {}, {}, {}, set()


# ----------------------------------------------------------------------------- learned script map
def _fold_token(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", anyascii(t).lower())


def _fold_component(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", anyascii(c).lower()).strip()


def learn_script_map(min_pair: int = 3, min_dice: float = 0.3, write: bool = True) -> dict:
    """Learn native-script -> Latin mappings from matched train pairs (Dice co-occurrence)."""
    raw = work_dir() / "raw"
    s1 = pl.read_parquet(raw / "train_source1.parquet")
    x = pl.concat([pl.read_parquet(raw / f"train_source{i}.parquet") for i in (2, 3)])
    gt = pl.read_parquet(raw / "train_ground_truth.parquet")
    links = (
        gt.filter(pl.col("matched_entity_ids") != "")
        .with_columns(pl.col("matched_entity_ids").str.split(","))
        .explode("matched_entity_ids")
        .rename({"source1_entity_id": "s1", "matched_entity_ids": "x"})
    )
    s1c = s1.select(
        pl.col("entity_id").alias("s1"),
        pl.col("business_name").str.to_lowercase().str.replace_all(r"[^a-z0-9]+", " ").alias("n1"),
        _canon_addr_text(pl.col("business_address")).alias("a1"),
    )
    out = {}
    for field, s1field, split_pat, fold in (
        ("business_name", "n1", r"\s+", _fold_token),
        ("business_address", "a1", r",", _fold_component),
    ):
        xn = x.filter(pl.col(field).str.contains(INDIC_RE)).select(
            pl.col("entity_id").alias("x"), pl.col(field).str.split(",") if split_pat == "," else pl.col(field).str.split(" ")
        )
        xn = xn.explode(field).filter(pl.col(field).str.contains(INDIC_RE))
        xn = xn.with_columns(pl.col(field).map_elements(fold, return_dtype=pl.String).alias("n")).select("x", "n").unique()
        pairs = links.join(xn.select("x").unique(), on="x").join(s1c, on="s1")
        if s1field == "n1":
            tgt = pairs.select("x", pl.col("n1").str.split(" ").alias("l")).explode("l")
        else:
            tgt = pairs.select("x", pl.col("a1").str.split(",").alias("l")).explode("l").with_columns(pl.col("l").str.strip_chars())
        tgt = tgt.filter(pl.col("l") != "").unique()
        co = xn.join(tgt, on="x").group_by("n", "l").len("c_nl")
        cn = xn.group_by("n").len("c_n")
        cl = tgt.group_by("l").len("c_l")
        co = co.join(cn, on="n").join(cl, on="l").with_columns(
            (2 * pl.col("c_nl") / (pl.col("c_n") + pl.col("c_l"))).alias("dice"),
            (pl.col("c_nl") / pl.col("c_n")).alias("p_l_given_n"),
        )
        # Frequent Latin words (e.g. "limited") have low Dice with any single script's spelling, so
        # among tokens that almost always co-occur, pick the one closest in spelling to the
        # anyascii transliteration; fall back to the highest-Dice token.
        co = co.filter((pl.col("c_nl") >= min_pair) & (pl.col("p_l_given_n") >= 0.3))
        co = co.with_columns(
            pl.struct("n", "l").map_elements(lambda r: fuzz.ratio(r["n"], r["l"]) / 100, return_dtype=pl.Float64).alias("sim")
        ).with_columns((pl.col("p_l_given_n") + pl.col("sim")).alias("score"))
        best = (
            co.filter((pl.col("sim") >= 0.25) | (pl.col("dice") >= min_dice))
            .sort("score", descending=True)
            .group_by("n", maintain_order=True)
            .first()
        )
        out["name" if s1field == "n1" else "addr"] = dict(zip(best["n"], best["l"]))
        print(field, "learned", best.height, "of", cn.height, "native keys")
    if write:
        (vpath("script_map.json")).write_text(json.dumps(out, ensure_ascii=False))
    return out


# ----------------------------------------------------------------------------- normalization
def _state_patterns():
    pats, reps = [], []
    for d in (US_STATES, IN_STATES):
        for k, v in d.items():
            pats.append(f" {k} ")
            reps.append(f" {v} ")
    return pats, reps


STATE_PATS, STATE_REPS = _state_patterns()


def _canon_addr_text(e: pl.Expr) -> pl.Expr:
    """Lowercase, punctuation->space within comma components, state phrases -> codes. Keeps commas."""
    e = e.str.to_lowercase().str.replace_all(r"\bnull\b", "")
    e = e.str.replace_all(r"[^\w,]+", " ")
    e = pl.lit(" ") + e.str.replace_all(r"\s*,\s*", " , ") + pl.lit(" ")
    for _ in range(2 if STATE_PATS else 0):
        e = e.str.replace_many(STATE_PATS, STATE_REPS)
    return e.str.replace_all(r"\s*,\s*", ",").str.replace_all(r"\s+", " ").str.strip_chars(" ,")


def _translit_name(s: str, m: dict) -> str:
    if s.isascii():
        return s
    out = []
    for t in s.split(" "):
        if re.search(INDIC_RE, t):
            k = _fold_token(t)
            out.append(m.get(k, k))
        else:
            out.append(anyascii(t))
    return " ".join(out)


def _translit_addr(s: str, m: dict) -> str:
    if s.isascii():
        return s
    out = []
    for c in s.split(","):
        if re.search(INDIC_RE, c):
            k = _fold_component(c)
            out.append(m.get(k, k))
        else:
            out.append(anyascii(c))
    return ",".join(out)


DOTTED_RE = re.compile(r"\b(?:[a-z]\.)+[a-z]\b\.?")  # dotted acronyms: "s.a.r.l." / "l.l.c" / "p.c."


def _join_dotted(s: str) -> str:
    """Collapse dotted acronyms to one token ("S.A.R.L." -> "sarl") so they match the undotted spelling."""
    return DOTTED_RE.sub(lambda m: m.group().replace(".", ""), s) if "." in s else s


def normalize(df: pl.DataFrame, smap: dict) -> pl.DataFrame:
    nm, am = smap["name"], smap["addr"]
    # numero sign ("n°", "nº", "№") -> "no" (a filler word); other degree/ordinal marks -> space
    df = df.with_columns(
        pl.col("business_address").str.replace_all(r"(?i)\bn\s*[°º]|№", " no ").str.replace_all(r"[°º]", " ")
    )
    df = df.with_columns(
        pl.col("business_name").str.contains(INDIC_RE).alias("native_name"),
        pl.col("business_address").str.contains(INDIC_RE).alias("native_addr"),
        pl.col("business_name").map_elements(lambda s: _translit_name(s, nm), return_dtype=pl.String).alias("_n"),
        pl.col("business_address").map_elements(lambda s: _translit_addr(s, am), return_dtype=pl.String).alias("_a"),
    )
    # ---- name
    n = (
        pl.col("_n").str.to_lowercase()
        .map_batches(lambda s: pl.Series([_join_dotted(v) for v in s.to_list()], dtype=pl.String), return_dtype=pl.String)
        .str.replace_all(r"\|.*$", " ")
        .str.replace_all(r"https?://\S+|www\.", " ")
        .str.replace_all(r"\.(com|net|org|in|co|fr|biz|info|us)\b", " ")
        .str.replace_all(r"\d[\d\s-]{6,}\d", " ")  # phone numbers
        .str.replace_all(r"[&+]", " and ")
        .str.replace_all(r"\bm/s\b", " ")
        .str.replace_all(r"[^a-z0-9]+", " ")
        .str.strip_chars()
    )
    df = df.with_columns(n.str.split(" ").alias("_nt"))
    df = df.with_columns(
        pl.col("_nt").list.eval(pl.element().replace(LEGAL)).list.unique(maintain_order=True).alias("_nt")
    )
    legal_vals = list(set(LEGAL.values()))
    df = df.with_columns(
        pl.col("_nt").list.eval(pl.element().filter(pl.element().is_in(legal_vals))).list.sort().list.join(" ").alias("legal"),
        pl.col("_nt").list.eval(
            pl.element().filter(~pl.element().is_in(legal_vals) & ~pl.element().is_in(list(NAME_DROP)) & (pl.element() != ""))
        ).alias("_core"),
    )
    df = df.with_columns(
        pl.col("_nt").list.eval(pl.element().filter(pl.element() != "")).list.join(" ").alias("name_n"),
        pl.col("_core").list.join(" ").alias("name_core"),
        pl.col("_core").list.join("").alias("name_ns"),
    )
    # ---- address
    a = _canon_addr_text(pl.col("_a"))
    a = (
        a.str.replace_all(r"\b(\d+)(st|nd|rd|th|er|e|eme|ème)\b", "$1")
        .str.replace_all(r"\b0+(\d)", "$1")
        .str.replace_all(r"_", " ")
    )
    df = df.with_columns(a.alias("addr_c"))  # keeps commas for component-level features
    toks = pl.col("addr_c").str.replace_all(",", " ").str.split(" ")
    df = df.with_columns(
        toks.list.eval(pl.element().replace(ADDR_ABBR))
        .list.eval(pl.element().filter(~pl.element().is_in(list(ADDR_DROP)) & (pl.element() != "")))
        .alias("_at")
    )
    df = df.with_columns(
        pl.col("_at").list.join(" ").alias("addr_n"),
        pl.col("_at").list.eval(pl.element().str.extract_all(r"\d+")).list.eval(pl.element().flatten())
        .list.unique().list.sort().list.join(" ").alias("nums"),
        pl.col("_at").list.eval(pl.element().filter(~pl.element().str.contains(r"\d"))).list.join(" ").alias("addr_alpha"),
    )
    df = df.with_columns((pl.col("addr_n") != "").alias("has_addr"))
    return df.select(
        pl.col("entity_id").alias("id"), "country", "name_n", "name_core", "name_ns", "legal",
        "addr_c", "addr_n", "addr_alpha", "nums", "has_addr", "native_name", "native_addr",
    )


def run(split: str, smap: dict) -> None:
    out = vpath("norm")
    out.mkdir(exist_ok=True)
    for i in (1, 2, 3):
        df = pl.read_parquet(work_dir() / "raw" / f"{split}_source{i}.parquet")
        normalize(df, smap).write_parquet(out / f"{split}_s{i}.parquet")
        print(split, i, df.height)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--learn", action="store_true")
    ap.add_argument("--split", choices=["train", "test", "all"], default="all")
    a = ap.parse_args()
    p = vpath("script_map.json")
    smap = learn_script_map() if a.learn or not p.exists() else json.loads(p.read_text())
    for s in (["train", "test"] if a.split == "all" else [a.split]):
        run(s, smap)
