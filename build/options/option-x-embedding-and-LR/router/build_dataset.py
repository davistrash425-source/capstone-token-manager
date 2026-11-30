"""Turn the hand-written files in data/raw/ into data/messages.jsonl with train/val/test splits.

    python -m router.build_dataset

Raw formats:
  tier<N>.txt          one message per line, all labelled tier N
  contrast_pairs.txt   "<tier> | <message>" lines, groups separated by blank lines
In both, "\\n" inside a line becomes a newline and lines starting with "#" are comments.

Each row: {"id", "message", "tier", "source", "label_method", "group", "split"}.
A contrast group always lands in one split, so the model can't see one half of a pair in
training and be tested on the other half.
"""

from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .config import DATASET_PATH, RAW_DIR, SEED

LABEL_METHOD = "claude-rubric-v1"


def _decode(line: str) -> str:
    return line.replace("\\n", "\n").strip()


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def read_raw() -> list[dict]:
    rows: list[dict] = []
    for tier in (1, 2, 3, 4):
        path = RAW_DIR / f"tier{tier}.txt"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            rows.append({"message": _decode(line), "tier": tier, "source": "single"})

    group_no = 0
    in_group = False
    for line in (RAW_DIR / "contrast_pairs.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        if not line.strip():
            in_group = False
            continue
        if not in_group:
            group_no += 1
            in_group = True
        tier_text, message = line.split("|", 1)
        rows.append({
            "message": _decode(message),
            "tier": int(tier_text.strip()),
            "source": "contrast",
            "group": f"contrast-{group_no:03d}",
        })
    return rows


def dedupe(rows: list[dict]) -> list[dict]:
    """Keep the first copy of each message. Report copies that disagree on the tier."""
    seen: dict[str, dict] = {}
    for row in rows:
        key = _normalise(row["message"])
        if key in seen:
            if seen[key]["tier"] != row["tier"]:
                print(f"  label conflict, kept tier {seen[key]['tier']}: {row['message'][:60]!r}")
            continue
        seen[key] = row
    return list(seen.values())


def assign_splits(rows: list[dict]) -> None:
    """~72% train, ~14% val, ~14% test, stratified by tier, contrast groups kept together."""
    for i, row in enumerate(rows):
        row["id"] = f"r{i:04d}"
        row.setdefault("group", row["id"])
        row["label_method"] = LABEL_METHOD

    y = np.array([r["tier"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    split_of = np.full(len(rows), "train", dtype=object)
    for fold, (_, idx) in enumerate(folds.split(np.zeros(len(rows)), y, groups)):
        if fold == 0:
            split_of[idx] = "test"
        elif fold == 1:
            split_of[idx] = "val"
    for row, split in zip(rows, split_of):
        row["split"] = split


def main() -> None:
    raw = read_raw()
    rows = dedupe(raw)
    assign_splits(rows)

    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "message", "tier", "source", "label_method", "group", "split"]
    with DATASET_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps({k: row[k] for k in fields}, ensure_ascii=False) + "\n")

    print(f"read {len(raw)} raw rows, wrote {len(rows)} unique rows to {DATASET_PATH}")
    by_split = Counter((r["split"], r["tier"]) for r in rows)
    for split in ("train", "val", "test"):
        counts = [by_split[(split, t)] for t in (1, 2, 3, 4)]
        print(f"  {split:5s} total={sum(counts):4d}  tiers 1-4: {counts}")
    tiers = Counter(r["tier"] for r in rows)
    print("  share per tier:", {t: f"{tiers[t] / len(rows):.0%}" for t in (1, 2, 3, 4)})


if __name__ == "__main__":
    main()
