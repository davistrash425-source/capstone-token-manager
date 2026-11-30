"""Embedding backends. Everything else only calls `embedder.embed(texts) -> np.ndarray`.

Backends:
  openai  text-embedding-3-small (1,536 dims). Needs OPENAI_API_KEY. The plan's main setup (E1).
  local   BAAI/bge-small-en-v1.5 via fastembed (384 dims). Free, offline after the first
          download (~70 MB, saved under .cache/). The plan's E2.
  auto    openai if OPENAI_API_KEY is set, otherwise local.

`CachedEmbedder` keeps vectors on disk keyed by a hash of the text, so training and
experiments never embed the same message twice.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from .config import CACHE_DIR, LOCAL_EMBED_MODEL, MAX_MESSAGE_CHARS, OPENAI_EMBED_MODEL


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, model: str = OPENAI_EMBED_MODEL, timeout: float = 10.0):
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set")
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(timeout=timeout, max_retries=2)

    def embed(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for start in range(0, len(texts), 256):
            batch = [t[:MAX_MESSAGE_CHARS] or " " for t in texts[start:start + 256]]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            out.extend(item.embedding for item in sorted(resp.data, key=lambda d: d.index))
        return np.asarray(out, dtype=np.float32)


class LocalEmbedder:
    name = "local"

    def __init__(self, model: str = LOCAL_EMBED_MODEL):
        from fastembed import TextEmbedding

        self.model = model
        self._model = TextEmbedding(model_name=model, cache_dir=str(CACHE_DIR / "fastembed"))

    def embed(self, texts: list[str]) -> np.ndarray:
        batch = [t[:MAX_MESSAGE_CHARS] or " " for t in texts]
        return np.asarray(list(self._model.embed(batch)), dtype=np.float32)


def get_embedder(name: str = "auto"):
    if name == "auto":
        name = "openai" if os.environ.get("OPENAI_API_KEY") else "local"
    if name == "openai":
        return OpenAIEmbedder()
    if name == "local":
        return LocalEmbedder()
    raise ValueError(f"unknown embedder {name!r} (use openai, local or auto)")


class CachedEmbedder:
    """Wraps an embedder with an on-disk cache (one .npz file per backend + model)."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.model = inner.model
        safe = self.model.replace("/", "_")
        self.path: Path = CACHE_DIR / f"embeddings-{self.name}-{safe}.npz"
        self._store: dict[str, np.ndarray] = {}
        if self.path.exists():
            data = np.load(self.path)
            self._store = dict(zip(data["keys"].tolist(), data["vectors"]))

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def embed(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        missing = list({k: t for k, t in zip(keys, texts) if k not in self._store}.items())
        if missing:
            vectors = self.inner.embed([t for _, t in missing])
            for (k, _), v in zip(missing, vectors):
                self._store[k] = v
            self.save()
        return np.stack([self._store[k] for k in keys])

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self._store.keys()))
        vectors = np.stack(list(self._store.values()))
        np.savez_compressed(self.path, keys=keys, vectors=vectors)
