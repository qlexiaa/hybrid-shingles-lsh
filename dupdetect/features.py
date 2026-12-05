"""Pair features for the duplicate classifier.

Features are computed only for candidate pairs produced by LSH, never for all
pairs. Per-product attributes are extracted once; pair features are then
vectorised with sparse matrices so that a few hundred thousand candidate pairs
take well under a second.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .clean import clean_title, clean_value
from .data import Product
from .representations import char_qgrams, descriptive_tokens, model_codes

BRAND_KEYS = ("Brand", "Brand Name", "Brand Name:")
_SIZE = re.compile(r"\b(\d{2,3})inch")  # first size in the title is the class size
_REFRESH = re.compile(r"\b(\d{2,4})hz\b")
_RES = re.compile(r"\b(480p|720p|1080p|1080i|2160p|4k)\b")

FEATURE_NAMES = [
    "minhash_sim",      # estimated Jaccard of the LSH representation
    "code_qgram_jacc",  # Jaccard of model-code character 3-grams
    "shared_code",      # an identical model code appears in both titles
    "code_missing",     # at least one title has no model code
    "desc_jacc",        # Jaccard of descriptive title words
    "kv_value_jacc",    # Jaccard of cleaned key-value values
    "brand_same",
    "brand_diff",
    "size_diff",
    "refresh_diff",
    "res_diff",
    "same_shop",
]


def _brand_vocabulary(products: list[Product]) -> set[str]:
    """Brands named in key-value pairs anywhere in the data (no labels used)."""
    vocab = set()
    for p in products:
        for k in BRAND_KEYS:
            if k in p.features:
                toks = clean_title(p.features[k]).split()
                if toks:
                    vocab.add(toks[0])
    return vocab


@dataclass
class ProductAttributes:
    shop: np.ndarray
    brand: np.ndarray
    size: np.ndarray
    refresh: np.ndarray
    res: np.ndarray
    codes: list[set[str]]
    code_q: sparse.csr_matrix
    desc: sparse.csr_matrix
    kv: sparse.csr_matrix


def _binary_matrix(sets: list[set[str]]) -> sparse.csr_matrix:
    vocab: dict[str, int] = {}
    rows, cols = [], []
    for i, s in enumerate(sets):
        for x in s:
            rows.append(i)
            cols.append(vocab.setdefault(x, len(vocab)))
    return sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(sets), max(1, len(vocab)))
    )


def extract_attributes(products: list[Product]) -> ProductAttributes:
    brands = _brand_vocabulary(products)
    shop, brand, size, refresh, res = [], [], [], [], []
    codes, code_q, desc, kv = [], [], [], []
    for p in products:
        title = clean_title(p.title)
        toks = title.split()
        b = ""
        for k in BRAND_KEYS:
            if k in p.features and clean_title(p.features[k]):
                b = clean_title(p.features[k]).split()[0]
                break
        if not b:
            b = next((t for t in toks if t in brands), "")
        m = _SIZE.search(title)
        r = _REFRESH.search(title)
        z = _RES.search(title)
        cs = model_codes(p.title)
        shop.append(p.shop)
        brand.append(b)
        size.append(m.group(1) if m else "")
        refresh.append(r.group(1) if r else "")
        res.append(z.group(1) if z else "")
        codes.append(set(cs))
        code_q.append({g for c in cs for g in char_qgrams(c, 3)})
        desc.append(descriptive_tokens(p.title, cs))
        kv.append({clean_value(v) for v in p.features.values() if clean_value(v)})
    return ProductAttributes(
        shop=np.array(shop), brand=np.array(brand), size=np.array(size),
        refresh=np.array(refresh), res=np.array(res), codes=codes,
        code_q=_binary_matrix(code_q), desc=_binary_matrix(desc), kv=_binary_matrix(kv),
    )


def _pair_jaccard(X: sparse.csr_matrix, I: np.ndarray, J: np.ndarray) -> np.ndarray:
    A, B = X[I], X[J]
    inter = np.asarray(A.multiply(B).sum(axis=1)).ravel()
    union = np.asarray(A.sum(axis=1)).ravel() + np.asarray(B.sum(axis=1)).ravel() - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def _differs(v: np.ndarray, I: np.ndarray, J: np.ndarray) -> np.ndarray:
    a, b = v[I], v[J]
    return ((a != "") & (b != "") & (a != b)).astype(float)


def pair_features(attr: ProductAttributes, pairs: np.ndarray, minhash_sim: np.ndarray) -> np.ndarray:
    """Feature matrix (len(pairs), len(FEATURE_NAMES)) for global index pairs."""
    if len(pairs) == 0:
        return np.zeros((0, len(FEATURE_NAMES)))
    I, J = pairs[:, 0], pairs[:, 1]
    shared = np.array([1.0 if attr.codes[i] & attr.codes[j] else 0.0 for i, j in pairs])
    missing = np.array([1.0 if not attr.codes[i] or not attr.codes[j] else 0.0 for i, j in pairs])
    bi, bj = attr.brand[I], attr.brand[J]
    cols = [
        minhash_sim,
        _pair_jaccard(attr.code_q, I, J),
        shared,
        missing,
        _pair_jaccard(attr.desc, I, J),
        _pair_jaccard(attr.kv, I, J),
        ((bi != "") & (bi == bj)).astype(float),
        _differs(attr.brand, I, J),
        _differs(attr.size, I, J),
        _differs(attr.refresh, I, J),
        _differs(attr.res, I, J),
        (attr.shop[I] == attr.shop[J]).astype(float),
    ]
    return np.column_stack(cols)
