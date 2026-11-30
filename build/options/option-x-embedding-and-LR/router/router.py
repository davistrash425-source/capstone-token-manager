"""The router: message + candidate models -> {tier, model, confidence}.

Fallback chain (the router always returns something):
  1. embedding + LR model   (models/embedding_lr.joblib)
  2. TF-IDF + LR model      (models/tfidf_lr.joblib), if the embedder or model fails
  3. DEFAULT_TIER, confidence 0.0, if both fail
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from .config import DEFAULT_MODELS, DEFAULT_TIER, LOW_CONFIDENCE, MAX_MESSAGE_CHARS, MODELS_DIR, TIERS
from .embed import get_embedder
from .features import build_matrix

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- input validation

def validate_input(data: dict) -> tuple[str, list[dict]]:
    if not isinstance(data, dict):
        raise ValueError("input must be a JSON object")
    message = data.get("message")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("'message' must be a non-empty string")
    role = data.get("role", "user")
    if role != "user":
        raise ValueError("'role' must be 'user' (the router only scores user messages)")

    models = data.get("models", DEFAULT_MODELS)
    if not isinstance(models, list) or not models:
        raise ValueError("'models' must be a non-empty list")
    clean = []
    for i, m in enumerate(models):
        if not isinstance(m, dict):
            raise ValueError(f"models[{i}] must be an object")
        name, tier = m.get("model"), m.get("tier")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"models[{i}].model must be a non-empty string")
        if isinstance(tier, bool) or not isinstance(tier, int) or tier not in TIERS:
            raise ValueError(f"models[{i}].tier must be an integer from {TIERS[0]} to {TIERS[-1]}")
        clean.append({"model": name.strip(), "tier": tier})
    return message[:MAX_MESSAGE_CHARS], clean


# ---------------------------------------------------------------- pure decision logic

def apply_low_confidence_rule(probs: dict[int, float], threshold: float = LOW_CONFIDENCE) -> tuple[int, float, bool]:
    """Return (tier, confidence, low_confidence). Below the threshold, take the higher of
    the top two tiers, because routing too low fails the task while too high only costs money."""
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_tier, top_p = ranked[0]
    if top_p >= threshold or len(ranked) == 1:
        return top_tier, top_p, False
    return max(top_tier, ranked[1][0]), top_p, True


def map_tier_to_model(tier: int, models: list[dict]) -> dict:
    """Pick a model for the tier: exact match, else the nearest tier above, else the highest.
    With several models on one tier, the first one listed wins."""
    exact = [m for m in models if m["tier"] == tier]
    if exact:
        return exact[0]
    above = [m for m in models if m["tier"] > tier]
    if above:
        return min(above, key=lambda m: m["tier"])
    return max(models, key=lambda m: m["tier"])


# ---------------------------------------------------------------- router

class Router:
    def __init__(self, model_dir: Path | str = MODELS_DIR, embedder=None):
        self.model_dir = Path(model_dir)
        self.primary = self._load("embedding_lr.joblib")
        self.fallback = self._load("tfidf_lr.joblib")
        self._embedder = embedder

    def _load(self, filename: str):
        path = self.model_dir / filename
        if not path.exists():
            log.warning("router model missing: %s", path)
            return None
        return joblib.load(path)

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = get_embedder(self.primary["embedder"])
        return self._embedder

    def predict_proba(self, message: str) -> tuple[dict[int, float] | None, str]:
        if self.primary is not None:
            try:
                X = build_matrix([message], self.embedder, self.primary["variant"])
                p = self.primary["clf"].predict_proba(X)[0]
                return _to_dict(self.primary["clf"].classes_, p), "embedding_lr"
            except Exception as exc:  # embedder down, no API key, bad model file...
                log.warning("embedding router failed, using TF-IDF fallback: %s", exc)
        if self.fallback is not None:
            try:
                clf = self.fallback["clf"]
                return _to_dict(clf.classes_, clf.predict_proba([message])[0]), "tfidf_lr"
            except Exception as exc:
                log.warning("TF-IDF fallback failed, using default tier: %s", exc)
        return None, "default"

    def choose(self, data: dict) -> dict:
        message, models = validate_input(data)
        probs, method = self.predict_proba(message)
        if probs is None:
            tier, confidence, low = DEFAULT_TIER, 0.0, True
            probs = {}
        else:
            tier, confidence, low = apply_low_confidence_rule(probs)
        chosen = map_tier_to_model(tier, models)
        return {
            "tier": tier,
            "model": chosen["model"],
            "confidence": round(float(confidence), 4),
            "model_tier": chosen["tier"],
            "low_confidence": low,
            "method": method,
            "probabilities": {str(t): round(float(p), 4) for t, p in sorted(probs.items())},
        }


def _to_dict(classes, probs) -> dict[int, float]:
    return {int(c): float(p) for c, p in zip(classes, np.asarray(probs))}


@lru_cache(maxsize=1)
def _default_router() -> Router:
    return Router()


def choose_model(data: dict) -> dict:
    """Module-level entry point used by the context manager and orchestrator."""
    return _default_router().choose(data)
