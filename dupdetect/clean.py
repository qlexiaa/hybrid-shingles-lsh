"""Text normalisation for product titles and key-value values.

Web shops write the same fact in many ways ("55-Inch", 55", 55 inch; "120 Hz",
120Hz, 120 hertz) and decorate titles with shop names and marketing words. The
cleaning below makes these spellings agree before any representation is built.
"""

from __future__ import annotations

import re

# Shop names and boilerplate that only tell us where a listing comes from.
SHOP_NOISE = [
    r"newegg\.com", r"best\s*buy", r"thenerds\.net", r"amazon\.com", r"amazon",
    r"\blcd tvs\b", r"refurbished:?", r"\(?\b20(?:1[0-9])\s+model\)?", r"\bmodel\)",
]

_INCH = re.compile(r"(\d+(?:\.\d+)?)\s*(?:-\s*)?(?:inches|inch|in\b|\"|”|''|“)", re.I)
_HZ = re.compile(r"(\d+(?:\.\d+)?)\s*(?:-\s*)?(?:hertz|hz)\b", re.I)
_NOISE = re.compile("|".join(SHOP_NOISE), re.I)
_SPACES = re.compile(r"\s+")


def normalise_units(text: str) -> str:
    text = _INCH.sub(r"\1inch ", text)
    text = _HZ.sub(r"\1hz ", text)
    return text


def clean_title(title: str) -> str:
    """Lower-case, unify units, drop shop boilerplate and most punctuation.

    Hyphens and slashes *inside* alphanumeric tokens are removed so that
    "LC-60LE650U" and "LC60LE650U" (or "E291I-A1" and "E291IA1") become the
    same string; between words they become spaces.
    """
    t = title.lower()
    t = normalise_units(t)
    t = _NOISE.sub(" ", t)
    t = re.sub(r"(?<=[a-z0-9])[-/.](?=[a-z0-9])", "", t)  # joins LC-60LE650U, E291I-A1
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return _SPACES.sub(" ", t).strip()


def clean_value(value: str) -> str:
    v = normalise_units(value.lower())
    v = re.sub(r"[^a-z0-9. ]", " ", v)
    return _SPACES.sub(" ", v).strip()
