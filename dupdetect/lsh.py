"""Minhashing and banded locality-sensitive hashing, implemented from scratch.

No LSH library is used (as the assignment requires). The only dependency is
NumPy for vectorised arithmetic.

Minhash. Each shingle is mapped to an integer id. The k-th minhash function is
the universal hash h_k(x) = (a_k * x + b_k) mod P with P = 2^31 - 1 a prime and
random a_k in [1, P), b_k in [0, P). The signature entry for a product is the
minimum of h_k over its shingles. For two sets S, T,
Pr[minhash(S) = minhash(T)] = Jaccard(S, T).

Banding. The n-row signature is cut into b bands of r rows (n = b * r). Two
products become a candidate pair if they agree on all r rows of at least one
band. A pair with Jaccard similarity s becomes a candidate with probability
1 - (1 - s^r)^b, an S-curve whose threshold is roughly (1/b)^(1/r).
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np

PRIME = (1 << 31) - 1


class MinHasher:
    def __init__(self, n_hashes: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n_hashes = n_hashes
        self.a = rng.integers(1, PRIME, size=n_hashes, dtype=np.int64)
        self.b = rng.integers(0, PRIME, size=n_hashes, dtype=np.int64)
        self._vocab: dict[str, int] = {}

    def _ids(self, shingles: set[str]) -> np.ndarray:
        ids = [self._vocab.setdefault(s, len(self._vocab) + 1) for s in sorted(shingles)]
        return np.asarray(ids, dtype=np.int64)

    def signatures(self, sets: list[set[str]]) -> np.ndarray:
        """Signature matrix of shape (n_products, n_hashes); empty sets get a row of -1."""
        sig = np.full((len(sets), self.n_hashes), -1, dtype=np.int64)
        for i, s in enumerate(sets):
            if not s:
                continue
            x = self._ids(s)  # ids < 2^31, a < 2^31: products fit in int64
            h = (self.a[:, None] * x[None, :] + self.b[:, None]) % PRIME
            sig[i] = h.min(axis=1)
        return sig


def lsh_candidates(sig: np.ndarray, bands: int, rows: int) -> set[tuple[int, int]]:
    """Candidate pairs (local row indices i < j) from banding the first bands*rows signature rows."""
    n_items, n_hashes = sig.shape
    if bands * rows > n_hashes:
        raise ValueError(f"b*r = {bands * rows} exceeds signature length {n_hashes}")
    valid = np.flatnonzero(sig[:, 0] >= 0)  # products without shingles never become candidates
    candidates: set[tuple[int, int]] = set()
    for band in range(bands):
        block = sig[valid, band * rows : (band + 1) * rows]
        buckets: dict[bytes, list[int]] = defaultdict(list)
        for local, row in zip(valid, block):
            buckets[row.tobytes()].append(int(local))
        for members in buckets.values():
            if len(members) > 1:
                candidates.update(itertools.combinations(members, 2))
    return candidates


def estimated_jaccard(sig: np.ndarray, pairs: np.ndarray, n_rows: int | None = None) -> np.ndarray:
    """Share of agreeing signature rows: an unbiased estimate of the Jaccard similarity."""
    s = sig if n_rows is None else sig[:, :n_rows]
    out = np.empty(len(pairs))
    for start in range(0, len(pairs), 20000):  # chunked: 720 int64 columns per pair add up fast
        p = pairs[start : start + 20000]
        out[start : start + len(p)] = (s[p[:, 0]] == s[p[:, 1]]).mean(axis=1)
    return out


def band_settings(n_hashes: int, max_rows: int = 40) -> list[tuple[int, int]]:
    """(b, r) = (floor(n / r), r) for r = 1..max_rows, ordered from loose (r = 1) to strict.

    Using every r rather than only the divisors of n gives a fine grid exactly
    where the trade-off happens (r between 3 and 15); at most r - 1 signature
    rows go unused.
    """
    return [(n_hashes // r, r) for r in range(1, max_rows + 1)]
