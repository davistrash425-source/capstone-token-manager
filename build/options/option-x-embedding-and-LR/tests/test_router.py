import json
from collections import defaultdict

import pytest

from router.config import DATASET_PATH, DEFAULT_MODELS, MODELS_DIR
from router.router import Router, apply_low_confidence_rule, map_tier_to_model, validate_input

MODELS = [{"model": "haiku", "tier": 1}, {"model": "sonnet", "tier": 2},
          {"model": "opus", "tier": 3}, {"model": "fable", "tier": 4}]
TRAINED = (MODELS_DIR / "embedding_lr.joblib").exists() and (MODELS_DIR / "tfidf_lr.joblib").exists()


# ---------------------------------------------------------------- input validation

@pytest.mark.parametrize("bad", [
    None, "a string", {}, {"message": ""}, {"message": "   "}, {"message": 42},
    {"message": "hi", "role": "assistant"},
    {"message": "hi", "models": []},
    {"message": "hi", "models": [{"model": "x", "tier": 5}]},
    {"message": "hi", "models": [{"model": "x", "tier": True}]},
    {"message": "hi", "models": [{"model": "", "tier": 1}]},
    {"message": "hi", "models": ["haiku"]},
])
def test_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        validate_input(bad)


def test_defaults_models_and_truncates():
    message, models = validate_input({"message": "x" * 50_000})
    assert len(message) == 20_000
    assert models == DEFAULT_MODELS


# ---------------------------------------------------------------- tier -> model mapping

def test_exact_tier():
    assert map_tier_to_model(3, MODELS)["model"] == "opus"


def test_missing_tier_uses_nearest_above():
    assert map_tier_to_model(2, [MODELS[0], MODELS[3], MODELS[2]])["model"] == "opus"


def test_missing_tier_with_nothing_above_uses_highest():
    assert map_tier_to_model(4, MODELS[:2])["model"] == "sonnet"


def test_first_listed_wins_on_a_tie():
    models = [{"model": "a", "tier": 2}, {"model": "b", "tier": 2}]
    assert map_tier_to_model(2, models)["model"] == "a"


# ---------------------------------------------------------------- low-confidence rule

def test_confident_prediction_is_kept():
    assert apply_low_confidence_rule({1: 0.1, 2: 0.7, 3: 0.15, 4: 0.05}) == (2, 0.7, False)


def test_low_confidence_takes_higher_of_top_two():
    tier, conf, low = apply_low_confidence_rule({1: 0.1, 2: 0.45, 3: 0.4, 4: 0.05})
    assert (tier, conf, low) == (3, 0.45, True)


def test_low_confidence_keeps_top_if_it_is_higher():
    tier, _, low = apply_low_confidence_rule({1: 0.3, 2: 0.05, 3: 0.2, 4: 0.45})
    assert tier == 4 and low


# ---------------------------------------------------------------- fallbacks

class BrokenEmbedder:
    name, model = "broken", "broken"

    def embed(self, texts):
        raise ConnectionError("embedding API is down")


def test_no_model_files_falls_back_to_default(tmp_path):
    out = Router(model_dir=tmp_path).choose({"message": "anything", "models": MODELS})
    assert out["method"] == "default" and out["tier"] == 2 and out["model"] == "sonnet"
    assert out["confidence"] == 0.0


@pytest.mark.skipif(not TRAINED, reason="run `python -m router.train` first")
def test_embedder_failure_falls_back_to_tfidf():
    out = Router(embedder=BrokenEmbedder()).choose({"message": "Fix the typo in the README", "models": MODELS})
    assert out["method"] == "tfidf_lr"
    assert out["tier"] in (1, 2, 3, 4)


# ---------------------------------------------------------------- end to end (trained model)

@pytest.fixture(scope="module")
def router():
    return Router()


@pytest.mark.skipif(not TRAINED, reason="run `python -m router.train` first")
def test_output_shape(router):
    out = router.choose({"message": "Add a --verbose flag to the CLI", "role": "user", "models": MODELS})
    assert set(out) >= {"tier", "model", "confidence"}
    assert out["method"] == "embedding_lr"
    assert 0.0 <= out["confidence"] <= 1.0
    assert abs(sum(out["probabilities"].values()) - 1.0) < 1e-3


@pytest.mark.skipif(not TRAINED, reason="run `python -m router.train` first")
@pytest.mark.parametrize("message, tier", [
    ("What does git stash do?", 1),
    ("Design a globally distributed payments platform with a double-entry ledger, from scratch", 4),
])
def test_obvious_cases(router, message, tier):
    assert router.choose({"message": message, "models": MODELS})["tier"] == tier


# ---------------------------------------------------------------- dataset sanity

def _rows():
    return [json.loads(l) for l in DATASET_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


@pytest.mark.skipif(not DATASET_PATH.exists(), reason="run `python -m router.build_dataset` first")
def test_dataset_rows_are_valid():
    rows = _rows()
    assert len(rows) >= 500
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["tier"] in (1, 2, 3, 4) and r["split"] in ("train", "val", "test") and r["message"].strip()
    shares = [sum(r["tier"] == t for r in rows) / len(rows) for t in (1, 2, 3, 4)]
    assert min(shares) >= 0.15


@pytest.mark.skipif(not DATASET_PATH.exists(), reason="run `python -m router.build_dataset` first")
def test_contrast_groups_stay_in_one_split():
    splits = defaultdict(set)
    for r in _rows():
        splits[r["group"]].add(r["split"])
    assert all(len(s) == 1 for s in splits.values())
