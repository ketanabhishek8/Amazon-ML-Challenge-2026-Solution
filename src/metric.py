# Authors: Abhishek Joshi, Suryaansh Jain (team DZ Blood) - Amazon ML Challenge 2026
"""Macro F0.5 exactly as defined by the challenge (per Source 1 entity, singletons included)."""
from typing import Dict, Iterable, Set


def f05_one(pred: Set[str], true: Set[str]) -> float:
    if not true:
        return 1.0 if not pred else 0.0
    if not pred:
        return 0.0
    tp = len(pred & true)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(true)
    return 1.25 * p * r / (0.25 * p + r)


def macro_f05(pred: Dict[str, Iterable[str]], true: Dict[str, Iterable[str]]) -> float:
    """Average over every key of `true`; missing predictions count as empty lists."""
    total = 0.0
    for s1, t in true.items():
        total += f05_one(set(pred.get(s1, ())), set(t))
    return total / len(true)


if __name__ == "__main__":
    ex = f05_one({"S2-00047", "S2-00193", "S3-00812"}, {"S2-00047", "S3-00812"})
    assert abs(ex - 0.7142857) < 1e-6, ex
    assert f05_one(set(), set()) == 1.0
    assert f05_one({"S2-1"}, set()) == 0.0
    assert f05_one(set(), {"S2-1"}) == 0.0
    assert macro_f05({"a": ["x"]}, {"a": ["x"], "b": []}) == 1.0
    print("metric ok", round(ex, 3))
