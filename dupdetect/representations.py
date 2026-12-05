"""Product representations used as input to minhashing.

`hybrid_shingles` is the representation proposed in the paper. Two earlier
representations are re-implemented as baselines so that they can be run
through exactly the same LSH and classification pipeline:

* `title_model_words`: model words from the title, as in MSMP [van Dam et al.].
* `title_kv_model_words`: title model words plus the numeric part of
  key-value values, as in MSMP+ [Hartveld et al.].
"""

from __future__ import annotations

import re

from .clean import clean_title, clean_value
from .data import Product

# Frequent title words that describe almost every TV and so carry no identity.
STOP_WORDS = frozenset(
    "hdtv tv class diag diagonal led lcd ledlcd with and series black hd full "
    "smart the of inch size widescreen television flat panel screen".split()
)

# Tokens that mix digits and letters but are units, not model codes (1080p, 120hz, 55inch, 3d ...).
_UNIT = re.compile(r"^\d+(?:inch|hz|p|i|k|w|mm|cm|lbs|lb|gb|ms|x|nd|th|st|rd|d)?$")
_HAS_LETTER = re.compile(r"[a-z]")
_HAS_DIGIT = re.compile(r"\d")
_MODEL_WORD = re.compile(r"([a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*)")
_NUMERIC_VALUE = re.compile(r"^(\d+(?:\.\d+)?)[a-z]*$")


def model_codes(title: str) -> list[str]:
    """Model-code-like tokens of a cleaned title: letters and digits mixed, not a unit, length >= 4."""
    codes = []
    for tok in clean_title(title).split():
        if len(tok) >= 4 and _HAS_LETTER.search(tok) and _HAS_DIGIT.search(tok) and not _UNIT.match(tok):
            codes.append(tok)
    return codes


def descriptive_tokens(title: str, codes: list[str] | None = None) -> set[str]:
    """Remaining informative words of the title: brand, series, size, resolution, refresh rate, panel type."""
    codes = set(model_codes(title) if codes is None else codes)
    return {t for t in clean_title(title).split() if t not in codes and t not in STOP_WORDS}


def char_qgrams(s: str, q: int = 3) -> set[str]:
    padded = f"#{s}#"
    return {padded[i : i + q] for i in range(max(1, len(padded) - q + 1))}


def hybrid_shingles(p: Product, q: int = 3) -> set[str]:
    """Proposed representation: character q-grams of model codes + descriptive title words.

    Character q-grams make two spellings of a model code overlap even when they
    are not identical (UN60F7500AFXZA vs UN60F7500; KDL-40EX500 vs KDL40EX500 is
    already unified by the cleaning). The descriptive words let a listing
    without a code in its title (common at Best Buy) still collide with its
    duplicates on brand, size, resolution and refresh rate.
    """
    codes = model_codes(p.title)
    shingles = {"c:" + g for c in codes for g in char_qgrams(c, q)}
    shingles |= {"w:" + t for t in descriptive_tokens(p.title, codes)}
    return shingles


def title_model_words(p: Product) -> set[str]:
    """Baseline (MSMP): model words extracted from the raw title."""
    return {m.group(1).lower() for m in _MODEL_WORD.finditer(p.title)}


def title_kv_model_words(p: Product) -> set[str]:
    """Baseline (MSMP+): model words from the cleaned title + numeric parts of key-value values."""
    s = {m.group(1) for m in _MODEL_WORD.finditer(clean_title(p.title))}
    for value in p.features.values():
        for tok in clean_value(value).split():
            m = _NUMERIC_VALUE.match(tok)
            if m:
                s.add("kv:" + m.group(1))
    return s


REPRESENTATIONS = {
    "hybrid": hybrid_shingles,
    "msmp": title_model_words,
    "msmp_plus": title_kv_model_words,
    # sensitivity variants of the proposed representation (q-gram length)
    "hybrid_q2": lambda p: hybrid_shingles(p, q=2),
    "hybrid_q4": lambda p: hybrid_shingles(p, q=4),
}

MAIN_REPRESENTATIONS = ["hybrid", "msmp", "msmp_plus"]
