"""F1 without the classifier, to compare representations on their own.

Two simple rules replace the logistic regression:
* "all candidates": every LSH candidate pair is called a duplicate (F1 = F1*);
* "similarity cut-off": a candidate is a duplicate if its minhash similarity is at
  least t, with t chosen on the training data for the best F1.

Same bootstraps and seeds as dupdetect.experiment.

python -m dupdetect.no_classifier --reps hybrid msmp msmp_plus
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .data import gold_pairs, load_products
from .experiment import candidate_pairs
from .lsh import MinHasher, estimated_jaccard
from .metrics import evaluate
from .representations import MAIN_REPRESENTATIONS, REPRESENTATIONS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/TVs-all-merged.json")
    ap.add_argument("--reps", nargs="+", default=MAIN_REPRESENTATIONS)
    ap.add_argument("--rows", nargs="+", type=int, default=[1, 2, 3, 4, 5, 8, 16])
    ap.add_argument("--hashes", type=int, default=720)
    ap.add_argument("--bootstraps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results/no_classifier.csv")
    a = ap.parse_args()

    products = load_products(a.data)
    n = len(products)
    model_of = np.array([p.model_id for p in products])
    rng = np.random.default_rng(a.seed)
    boots = []
    for _ in range(a.bootstraps):
        train = np.unique(rng.integers(0, n, size=n))
        boots.append((train, np.setdiff1d(np.arange(n), train)))

    rows = []
    for rep in a.reps:
        sig = MinHasher(a.hashes, seed=a.seed).signatures([REPRESENTATIONS[rep](p) for p in products])
        for r in a.rows:
            b = a.hashes // r
            for k, (train, test) in enumerate(boots):
                c = candidate_pairs(sig, train, b, r)
                s = estimated_jaccard(sig, c)
                y = model_of[c[:, 0]] == model_of[c[:, 1]]
                order = np.argsort(-s)
                f1 = 2 * np.cumsum(y[order]) / (np.arange(1, len(order) + 1) + len(gold_pairs(products, list(train))))
                cut = s[order][int(np.argmax(f1))] if len(order) else 1.0
                ct = candidate_pairs(sig, test, b, r)
                st = estimated_jaccard(sig, ct)
                gold = gold_pairs(products, list(test))
                cand = set(map(tuple, ct.tolist()))
                rows.append({
                    "representation": rep, "rows": r, "bands": b, "bootstrap": k,
                    "fraction": evaluate(len(test), cand, cand, gold)["fraction"],
                    "F1_all_candidates": evaluate(len(test), cand, cand, gold)["F1"],
                    "F1_similarity_cutoff": evaluate(len(test), cand, set(map(tuple, ct[st >= cut].tolist())), gold)["F1"],
                    "cutoff": cut,
                })
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.groupby(["representation", "rows"])[["fraction", "F1_all_candidates", "F1_similarity_cutoff", "cutoff"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    main()
