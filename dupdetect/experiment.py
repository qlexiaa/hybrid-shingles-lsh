"""Bootstrap evaluation of LSH + classifier for several representations.

For each bootstrap: draw n products with replacement; the distinct drawn
products (about 63%) are the training set and the products never drawn are the
test set. For every band setting (b, r) the classifier is trained on the LSH
candidates of the training set and evaluated on the LSH candidates of the test
set. A reference setting "all" compares every pair (no LSH).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .classifier import PairClassifier
from .data import gold_pairs, load_products
from .features import FEATURE_NAMES, extract_attributes, pair_features
from .lsh import MinHasher, band_settings, estimated_jaccard, lsh_candidates
from .metrics import evaluate
from .representations import MAIN_REPRESENTATIONS, REPRESENTATIONS


def candidate_pairs(sig: np.ndarray, ids: np.ndarray, bands: int | None, rows: int | None) -> np.ndarray:
    """Global-index candidate pairs among `ids` (sorted); bands=None means all pairs."""
    if bands is None:
        i, j = np.triu_indices(len(ids), 1)
        return np.column_stack([ids[i], ids[j]])
    local = lsh_candidates(sig[ids], bands, rows)
    if not local:
        return np.zeros((0, 2), dtype=np.int64)
    arr = np.array(sorted(local), dtype=np.int64)
    return ids[arr]


def run(
    data_path: str,
    reps: list[str],
    n_bootstraps: int = 10,
    n_hashes: int = 720,
    seed: int = 2026,
    max_rows: int = 40,
    include_all_pairs: bool = True,
    out_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    products = load_products(data_path)
    n = len(products)
    model_of = np.array([p.model_id for p in products])
    attr = extract_attributes(products)  # label-free per-product attributes
    settings: list[tuple[int | None, int | None]] = list(band_settings(n_hashes, max_rows))
    if include_all_pairs:
        settings.append((None, None))

    # Same bootstrap samples for every representation, so differences are not sampling noise.
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_bootstraps):
        draw = rng.integers(0, n, size=n)
        train = np.unique(draw)
        test = np.setdiff1d(np.arange(n), train)
        boots.append((train, test))

    rows, coefs = [], {}
    for rep in reps:
        t0 = time.perf_counter()
        sets = [REPRESENTATIONS[rep](p) for p in products]
        sig = MinHasher(n_hashes, seed=seed).signatures(sets)
        sig_time = time.perf_counter() - t0
        for k, (train, test) in enumerate(boots):
            g_train = gold_pairs(products, list(train))
            g_test = gold_pairs(products, list(test))
            for bands, r in settings:
                tr = candidate_pairs(sig, train, bands, r)
                y = (model_of[tr[:, 0]] == model_of[tr[:, 1]]).astype(int) if len(tr) else np.zeros(0, int)
                clf = PairClassifier().fit(
                    pair_features(attr, tr, estimated_jaccard(sig, tr)), y, len(g_train)
                )
                t1 = time.perf_counter()
                te = candidate_pairs(sig, test, bands, r)
                t2 = time.perf_counter()
                pred = clf.predict(pair_features(attr, te, estimated_jaccard(sig, te)))
                t3 = time.perf_counter()
                cand = set(map(tuple, te.tolist()))
                predicted = set(map(tuple, te[pred].tolist()))
                m = evaluate(len(test), cand, predicted, g_test)
                m.update(
                    representation=rep, bootstrap=k, bands=bands if bands else 0,
                    rows=r if r else 0, n_test=len(test), n_train=len(train),
                    threshold=clf.threshold, lsh_seconds=t2 - t1, classify_seconds=t3 - t2,
                    signature_seconds=sig_time,
                )
                rows.append(m)
                if k == 0 and bands is not None and r == 8:
                    coefs[rep] = clf.coefficients(FEATURE_NAMES)
            print(f"[{rep}] bootstrap {k + 1}/{n_bootstraps} done", flush=True)
        if out_dir is not None:  # one file per representation, written as soon as it is complete
            pd.DataFrame([r for r in rows if r["representation"] == rep]).to_csv(out_dir / f"runs_{rep}.csv", index=False)
    return pd.DataFrame(rows), coefs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/TVs-all-merged.json")
    ap.add_argument("--reps", nargs="+", default=MAIN_REPRESENTATIONS, choices=list(REPRESENTATIONS))
    ap.add_argument("--bootstraps", type=int, default=10)
    ap.add_argument("--hashes", type=int, default=720)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-rows", type=int, default=40)
    ap.add_argument("--no-all-pairs", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df, coefs = run(a.data, a.reps, a.bootstraps, a.hashes, a.seed, a.max_rows, not a.no_all_pairs, out)
    for rep, c in coefs.items():
        with open(out / f"coefficients_{rep}_r8_boot0.json", "w") as fh:
            json.dump(c, fh, indent=2)
    print(f"wrote {len(df)} rows to {out}/runs_<representation>.csv")


if __name__ == "__main__":
    main()
