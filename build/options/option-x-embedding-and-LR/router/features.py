"""Turn messages into the matrix the logistic regression sees.

Variants (the plan's experiments):
  whole           one embedding of the whole message                    (E1 / E2)
  whole+chunks    whole embedding + max-pooled embeddings of ~60-word chunks  (E3)
  split_code      embedding of the instruction + embedding of pasted code/logs (E4)
  whole+features  whole embedding + a few simple structural features          (E5)

The same function is used at training time and in the router, so they can't drift apart.
"""

from __future__ import annotations

import re

import numpy as np

VARIANTS = ("whole", "whole+chunks", "split_code", "whole+features")

_FILE_RE = re.compile(r"\b[\w./-]+\.(py|js|jsx|ts|tsx|go|rs|java|cs|rb|php|c|cpp|h|md|json|ya?ml|toml|sql|sh|css|html)\b")
_FENCE_RE = re.compile(r"```.*?```", re.S)


def split_instruction_and_code(text: str) -> tuple[str, str]:
    """Separate the request from pasted code, tracebacks and logs (best effort)."""
    code_parts = _FENCE_RE.findall(text)
    rest = _FENCE_RE.sub(" ", text)
    instruction, pasted = [], []
    for line in rest.split("\n"):
        stripped = line.strip()
        looks_like_code = (
            line.startswith(("    ", "\t"))
            or stripped.startswith(("Traceback", "File \"", "at ", "$ ", ">>> "))
            or re.match(r"^\w*(Error|Exception)\b", stripped)
            or stripped.endswith((";", "{", "}", ")"))
        )
        (pasted if looks_like_code and stripped else instruction).append(line)
    code = "\n".join(code_parts + pasted).strip()
    return "\n".join(instruction).strip() or text, code


def chunk(text: str, words: int = 60) -> list[str]:
    tokens = text.split()
    if len(tokens) <= words:
        return [text]
    return [" ".join(tokens[i:i + words]) for i in range(0, len(tokens), words)]


def structural_features(texts: list[str]) -> np.ndarray:
    rows = []
    for t in texts:
        _, code = split_instruction_and_code(t)
        rows.append([
            np.log1p(len(t)),
            np.log1p(len(t.split())),
            np.log1p(t.count("\n")),
            float(bool(code)),
            np.log1p(len(_FILE_RE.findall(t))),
            float(t.strip().endswith("?")),
            float(bool(re.match(r"^(what|how|why|explain|when|where|which|is|does|can)\b", t.strip(), re.I))),
        ])
    return np.asarray(rows, dtype=np.float32)


def build_matrix(texts: list[str], embedder, variant: str = "whole") -> np.ndarray:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    whole = embedder.embed(texts)
    if variant == "whole":
        return whole
    if variant == "whole+features":
        return np.hstack([whole, structural_features(texts)])
    if variant == "whole+chunks":
        pooled = []
        for t, w in zip(texts, whole):
            pieces = chunk(t)
            pooled.append(w if len(pieces) == 1 else embedder.embed(pieces).max(axis=0))
        return np.hstack([whole, np.stack(pooled)])
    # split_code
    parts = [split_instruction_and_code(t) for t in texts]
    instr = embedder.embed([p[0] for p in parts])
    has_code = [i for i, p in enumerate(parts) if p[1]]
    code = np.zeros_like(instr)
    if has_code:
        code[has_code] = embedder.embed([parts[i][1] for i in has_code])
    return np.hstack([instr, code])
