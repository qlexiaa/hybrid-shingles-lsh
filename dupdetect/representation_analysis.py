"""How well does each representation separate duplicates, before any hashing?

Ranks all pairs by their exact Jaccard similarity under a representation and
reports the fraction of pairs one would need to compare to reach a given pair
completeness. LSH approximates this ranking, so it bounds what banding can do.

python -m dupdetect.representation_analysis --data data/TVs-all-merged.json
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import sparse

from .data import gold_pairs, load_products
from .representations import REPRESENTATIONS


def exact_jaccard_upper_triangle(sets: list[set[str]]) -> np.ndarray:
    vocab: dict[str, int] = {}
    rows, cols = [], []
    for i, s in enumerate(sets):
        for x in s:
            rows.append(i)
            cols.append(vocab.setdefault(x, len(vocab)))
    X = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(sets), len(vocab)))
    inter = (X @ X.T).toarray()
    size = np.asarray(X.sum(axis=1)).ravel()
    union = size[:, None] + size[None, :] - inter
    J = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return J[np.triu_indices(len(sets), 1)]


def analyse(data_path: str) -> pd.DataFrame:
    products = load_products(data_path)
    n = len(products)
    gold = np.zeros((n, n), dtype=bool)
    for a, b in gold_pairs(products):
        gold[a, b] = True
    g = gold[np.triu_indices(n, 1)]
    out = []
    for name, rep in REPRESENTATIONS.items():
        J = exact_jaccard_upper_triangle([rep(p) for p in products])
        found = np.cumsum(g[np.argsort(-J, kind="stable")])
        row = {"representation": name, "fraction_J_positive": float((J > 0).mean())}
        for pc in (0.8, 0.9, 0.95):
            k = int(np.searchsorted(found, pc * g.sum()))
            row[f"fraction_for_PC_{pc}"] = (k + 1) / len(g)
        out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/TVs-all-merged.json")
    ap.add_argument("--out", default="results/representation_analysis.csv")
    a = ap.parse_args()
    df = analyse(a.data)
    df.to_csv(a.out, index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
