"""What does the pair classifier rely on? Standardised coefficients per bootstrap.

Refits the classifier on the training candidates of each bootstrap for one band
setting (default r = 5, b = 144) with the same seeds as the main experiment, and
writes the standardised logistic-regression coefficients and the chosen decision
threshold to results/classifier_r<r>.csv.

python -m dupdetect.inspect_classifier --rows 5
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .classifier import PairClassifier
from .data import gold_pairs, load_products
from .experiment import candidate_pairs
from .features import FEATURE_NAMES, extract_attributes, pair_features
from .lsh import MinHasher, estimated_jaccard
from .representations import REPRESENTATIONS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/TVs-all-merged.json")
    ap.add_argument("--rep", default="hybrid")
    ap.add_argument("--rows", type=int, default=5)
    ap.add_argument("--hashes", type=int, default=720)
    ap.add_argument("--bootstraps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    products = load_products(a.data)
    n = len(products)
    model_of = np.array([p.model_id for p in products])
    attr = extract_attributes(products)
    sig = MinHasher(a.hashes, seed=a.seed).signatures([REPRESENTATIONS[a.rep](p) for p in products])
    bands = a.hashes // a.rows
    rng = np.random.default_rng(a.seed)  # same draws as dupdetect.experiment
    rows = []
    for k in range(a.bootstraps):
        train = np.unique(rng.integers(0, n, size=n))
        tr = candidate_pairs(sig, train, bands, a.rows)
        y = (model_of[tr[:, 0]] == model_of[tr[:, 1]]).astype(int)
        clf = PairClassifier().fit(pair_features(attr, tr, estimated_jaccard(sig, tr)), y,
                                   len(gold_pairs(products, list(train))))
        row = {"bootstrap": k, "threshold": clf.threshold, "n_candidates": len(tr), "n_dup_candidates": int(y.sum())}
        row.update(clf.coefficients(FEATURE_NAMES))
        rows.append(row)
    df = pd.DataFrame(rows)
    out = a.out or f"results/classifier_{a.rep}_r{a.rows}.csv"
    df.to_csv(out, index=False)
    print(df.drop(columns="bootstrap").agg(["mean", "std"]).T.round(3).to_string())


if __name__ == "__main__":
    main()
