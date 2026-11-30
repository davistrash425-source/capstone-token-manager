"""Paths and constants shared by the router package."""

from pathlib import Path

OPTION_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = OPTION_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
DATASET_PATH = DATA_DIR / "messages.jsonl"
CACHE_DIR = OPTION_DIR / ".cache"          # embedding vectors + downloaded local models (gitignored)
MODELS_DIR = OPTION_DIR / "models"         # trained models + evaluation report

TIERS = (1, 2, 3, 4)
DEFAULT_TIER = 2                            # used when every model fails
LOW_CONFIDENCE = 0.5                        # below this, pick the higher of the top two tiers
MAX_MESSAGE_CHARS = 20_000                  # input validation: longer messages are truncated

OPENAI_EMBED_MODEL = "text-embedding-3-small"
LOCAL_EMBED_MODEL = "BAAI/bge-small-en-v1.5"

DEFAULT_MODELS = [
    {"model": "claude-haiku-5-5", "tier": 1},
    {"model": "claude-sonnet-5-5", "tier": 2},
    {"model": "claude-opus-5-5", "tier": 3},
    {"model": "claude-fable-5-2", "tier": 4},
]

SEED = 42
