# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""TSV -> parquet conversion and shared path helpers."""
import argparse
import os
from pathlib import Path

import polars as pl

COLS = ["entity_id", "business_name", "business_address", "country"]


def data_dir() -> Path:
    return Path(os.environ.get("ER_DATA", "student_resource/dataset"))


def work_dir() -> Path:
    p = Path(os.environ.get("ER_WORK", "work"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_tsv(path: Path) -> pl.DataFrame:
    # quote_char=None: names contain quotes/apostrophes that must stay literal.
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False)
    return df.with_columns(pl.all().fill_null(""))


def vpath(name: str) -> Path:
    """Versioned artefact path: ER_VER=v2_ -> work/v2_<name>. Raw data and the script map stay shared."""
    return work_dir() / f"{os.environ.get('ER_VER', '')}{name}"


def count_lines(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(buf.count(b"\n") for buf in iter(lambda: f.read(1 << 24), b""))


def convert(split: str) -> None:
    out = work_dir() / "raw"
    out.mkdir(exist_ok=True)
    names = [f"{split}_source{i}" for i in (1, 2, 3)]
    if split == "train":
        names.append("train_ground_truth")
    for name in names:
        src = data_dir() / split / f"{name}.tsv"
        df = read_tsv(src)
        n_lines = count_lines(src) - 1
        assert df.height == n_lines, f"{name}: parsed {df.height} rows, file has {n_lines}"
        if "entity_id" in df.columns:
            assert df.columns == COLS, df.columns
            assert df["entity_id"].n_unique() == df.height, f"{name}: duplicate ids"
        df.write_parquet(out / f"{name}.parquet")
        print(f"{name}: {df.height:,} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test", "all"], default="all")
    a = ap.parse_args()
    for s in (["train", "test"] if a.split == "all" else [a.split]):
        convert(s)
