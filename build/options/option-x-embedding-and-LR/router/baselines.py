"""Baselines the router has to beat: always tier 2, a keyword rule, and TF-IDF + LR (Option 1).
TF-IDF + LR is also the router's offline fallback."""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import SEED


def always_tier_2(texts: list[str]) -> np.ndarray:
    return np.full(len(texts), 2)


_T4 = re.compile(r"\b(plan|architect\w*|design|migrat\w*|from scratch|platform|rewrite|roadmap|strategy)\b", re.I)
_T3 = re.compile(r"\b(why|randomly|sometimes|intermittent\w*|slow\w*|leak\w*|race|flaky|across|refactor\w*|integrate|performance|investigate|profile)\b", re.I)
_T1 = re.compile(r"^(what|what's|how do i|how to|explain|why does)\b|\b(typo|rename|spelling)\b", re.I)


def keyword_rule(texts: list[str]) -> np.ndarray:
    out = []
    for t in texts:
        if _T4.search(t):
            out.append(4)
        elif _T3.search(t):
            out.append(3)
        elif _T1.search(t.strip()):
            out.append(1)
        else:
            out.append(2)
    return np.asarray(out)


def make_tfidf_lr(C: float = 3.0) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, lowercase=True)),
        ("lr", LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=SEED)),
    ])
