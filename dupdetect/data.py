"""Loading the TV data set and building the gold standard.

The JSON file maps a modelID to the list of offers (one per Web shop listing)
for that model. We flatten it into a list of products. The modelID is kept on
each product only so that the evaluation code can build the gold pairs; the
detection pipeline (representation, LSH, classifier features) never reads it.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Product:
    idx: int
    shop: str
    title: str
    features: dict[str, str] = field(default_factory=dict)
    model_id: str = ""  # gold label: used for evaluation and training labels only


def load_products(path: str | Path) -> list[Product]:
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    products: list[Product] = []
    for model_id, offers in raw.items():
        for offer in offers:
            products.append(
                Product(
                    idx=len(products),
                    shop=offer["shop"],
                    title=offer["title"],
                    features=dict(offer.get("featuresMap", {})),
                    model_id=model_id,
                )
            )
    return products


def gold_pairs(products: list[Product], subset: list[int] | None = None) -> set[tuple[int, int]]:
    """All true duplicate pairs (i, j), i < j, among `subset` (default: all)."""
    ids = range(len(products)) if subset is None else subset
    by_model: dict[str, list[int]] = {}
    for i in ids:
        by_model.setdefault(products[i].model_id, []).append(i)
    pairs: set[tuple[int, int]] = set()
    for members in by_model.values():
        for a, b in itertools.combinations(sorted(members), 2):
            pairs.add((a, b))
    return pairs
