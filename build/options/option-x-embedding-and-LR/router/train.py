"""Train the router (plan steps 4-10) and write models/report.md.

    python -m router.train                          # auto embedder, best variant from the experiments
    python -m router.train --embedder openai        # once OPENAI_API_KEY is set
    python -m router.train --variant whole+features --calibrate yes

What it does:
  1. Embed every message once (cached in .cache/).
  2. Tune the LR's C with grouped, stratified 5-fold cross-validation on the train split.
  3. Decide on calibration using the val split (keep it only if it lowers ECE without hurting macro-F1).
  4. Compare against the baselines on val.
  5. Refit on train+val, score once on the untouched test split, save the models.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import baselines
from .config import DATASET_PATH, MODELS_DIR, SEED
from .embed import CachedEmbedder, get_embedder
from .evaluate import confusion_md, evaluate_model, routing_metrics, table
from .features import VARIANTS, build_matrix

C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
TFIDF_C_GRID = [0.3, 1.0, 3.0, 10.0, 30.0]
DEFAULT_VARIANT = "whole"


def load_dataset() -> dict[str, dict]:
    rows = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    out = {}
    for split in ("train", "val", "test"):
        part = [r for r in rows if r["split"] == split]
        out[split] = {
            "texts": [r["message"] for r in part],
            "y": np.array([r["tier"] for r in part]),
            "groups": np.array([r["group"] for r in part]),
        }
    return out


def make_lr(C: float = 1.0) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=SEED)),
    ])


def tune(estimator, grid: dict, X, y, groups) -> tuple[object, dict]:
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = GridSearchCV(estimator, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    search.fit(X, y, groups=groups)
    return search.best_estimator_, {"best_params": search.best_params_, "cv_macro_f1": float(search.best_score_)}


def calibrate(clf: Pipeline, X, y) -> CalibratedClassifierCV:
    cal = CalibratedClassifierCV(clf, method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    return cal.fit(X, y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="auto", choices=["auto", "openai", "local"])
    ap.add_argument("--variant", default=DEFAULT_VARIANT, choices=VARIANTS)
    ap.add_argument("--calibrate", default="auto", choices=["auto", "yes", "no"])
    args = ap.parse_args()

    data = load_dataset()
    embedder = CachedEmbedder(get_embedder(args.embedder))
    print(f"embedder: {embedder.name} ({embedder.model}), variant: {args.variant}")
    X = {s: build_matrix(data[s]["texts"], embedder, args.variant) for s in data}
    y = {s: data[s]["y"] for s in data}
    print(f"feature matrix: {X['train'].shape[1]} columns, train rows: {X['train'].shape[0]}")

    # --- 2. tune C on train
    lr, lr_cv = tune(make_lr(), {"lr__C": C_GRID}, X["train"], y["train"], data["train"]["groups"])
    best_C = lr_cv["best_params"]["lr__C"]
    print(f"best C = {best_C}, CV macro-F1 = {lr_cv['cv_macro_f1']:.3f}")

    # --- 3. calibration decision on val
    val_plain = evaluate_model(lr, X["val"], y["val"])
    cal = calibrate(make_lr(best_C), X["train"], y["train"])
    val_cal = evaluate_model(cal, X["val"], y["val"])
    if args.calibrate == "auto":
        use_cal = (val_cal["calibration"]["ece"] < val_plain["calibration"]["ece"]
                   and val_cal["raw"]["macro_f1"] >= val_plain["raw"]["macro_f1"] - 0.01)
    else:
        use_cal = args.calibrate == "yes"
    val_main = val_cal if use_cal else val_plain
    print(f"calibration: {'on' if use_cal else 'off'} (val ECE plain {val_plain['calibration']['ece']:.3f}, "
          f"calibrated {val_cal['calibration']['ece']:.3f})")

    # --- 4. baselines on val
    tfidf, tfidf_cv = tune(baselines.make_tfidf_lr(), {"lr__C": TFIDF_C_GRID},
                           data["train"]["texts"], y["train"], data["train"]["groups"])
    tfidf_C = tfidf_cv["best_params"]["lr__C"]

    def baseline_rows(split: str, tfidf_model) -> dict:
        texts = data[split]["texts"]
        return {
            "Always tier 2": routing_metrics(y[split], baselines.always_tier_2(texts)),
            "Keyword rule": routing_metrics(y[split], baselines.keyword_rule(texts)),
            "TF-IDF + LR (Option 1)": evaluate_model(tfidf_model, texts, y[split])["raw"],
        }

    val_rows = {**baseline_rows("val", tfidf),
                "Embedding + LR": val_main["raw"],
                "Embedding + LR, low-confidence rule": val_main["with_rule"]}
    print("\nValidation\n" + table(val_rows))

    # --- 5. refit on train+val, final test score
    X_tv = np.vstack([X["train"], X["val"]])
    y_tv = np.concatenate([y["train"], y["val"]])
    final = calibrate(make_lr(best_C), X_tv, y_tv) if use_cal else make_lr(best_C).fit(X_tv, y_tv)
    final_tfidf = baselines.make_tfidf_lr(tfidf_C).fit(data["train"]["texts"] + data["val"]["texts"], y_tv)
    test_main = evaluate_model(final, X["test"], y["test"])
    test_rows = {**baseline_rows("test", final_tfidf),
                 "Embedding + LR": test_main["raw"],
                 "Embedding + LR, low-confidence rule": test_main["with_rule"]}
    print("\nTest\n" + table(test_rows))

    # --- save
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "trained_at": dt.datetime.now().isoformat(timespec="seconds"),
        "embedder": embedder.name, "embed_model": embedder.model, "variant": args.variant,
        "C": best_C, "calibrated": use_cal, "train_rows": int(len(y_tv)),
    }
    joblib.dump({**meta, "clf": final}, MODELS_DIR / "embedding_lr.joblib")
    joblib.dump({"trained_at": meta["trained_at"], "C": tfidf_C, "clf": final_tfidf}, MODELS_DIR / "tfidf_lr.joblib")

    report = {"config": meta, "cv": lr_cv, "tfidf_cv": tfidf_cv,
              "val": {"embedding_lr": val_main, "calibrated_vs_plain_ece":
                      [val_cal["calibration"]["ece"], val_plain["calibration"]["ece"]]},
              "test": {"embedding_lr": test_main,
                       "baselines": {k: v for k, v in test_rows.items() if not k.startswith("Embedding")}}}
    (MODELS_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (MODELS_DIR / "report.md").write_text(render_report(meta, lr_cv, val_rows, test_rows, test_main), encoding="utf-8")
    print(f"\nsaved models and report to {MODELS_DIR}")


def render_report(meta, lr_cv, val_rows, test_rows, test_main) -> str:
    rel = "\n".join(f"| {r['bin']} | {r['n']} | {r['avg_confidence']:.2f} | {r['accuracy']:.2f} |"
                    for r in test_main["calibration"]["reliability"])
    return f"""# Router training report (generated by `python -m router.train`)

Trained {meta['trained_at']}. Embedder `{meta['embedder']}` ({meta['embed_model']}), variant `{meta['variant']}`,
C = {meta['C']}, calibrated = {meta['calibrated']}, CV macro-F1 on train = {lr_cv['cv_macro_f1']:.3f}.

Under-routing = picked a tier that is too weak (the task fails). Over-routing = too strong (wasted money).
"Low-confidence rule" = what the router actually returns: below 0.5 confidence it takes the higher of the top two tiers.

## Validation (model trained on train only)

{table(val_rows)}

## Test (model refit on train + val, test split never used before this)

{table(test_rows)}

### Confusion matrix on test (raw predictions)

{confusion_md(test_main['raw']['confusion'])}

### Calibration on test

ECE = {test_main['calibration']['ece']:.3f}. Share of test messages below 0.5 confidence: {test_main['low_confidence_share']:.0%}.

| Confidence bin | n | Avg confidence | Accuracy |
|---|---|---|---|
{rel}
"""


if __name__ == "__main__":
    main()
