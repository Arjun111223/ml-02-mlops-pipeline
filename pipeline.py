"""Training pipeline with data validation, champion/challenger promotion,
shadow scoring, a model card and reproducible lineage."""
from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from registry import ModelRegistry


# --------------------------------------------------------------------------- #
# data validation — a bad dataset must fail the build, not the model
# --------------------------------------------------------------------------- #
@dataclass
class Expectation:
    column: str
    rule: str
    check: callable


def validate(X, feature_names, y) -> tuple[bool, list[str]]:
    problems = []
    if np.isnan(X).any():
        problems.append("null values present in the feature matrix")
    if np.isinf(X).any():
        problems.append("infinite values present in the feature matrix")
    rate = float(y.mean())
    if not 0.02 <= rate <= 0.6:
        problems.append(f"label rate {rate:.3f} outside the expected [0.02, 0.60]")
    for i, name in enumerate(feature_names):
        col = X[:, i]
        if np.nanstd(col) == 0:
            problems.append(f"{name}: zero variance")
        if name in ("tenure_months", "monthly_charges") and (col < 0).any():
            problems.append(f"{name}: negative values")
    # duplicate-row canary
    if len(np.unique(X, axis=0)) < 0.95 * len(X):
        problems.append("more than 5% duplicate rows")
    return (not problems), problems


# --------------------------------------------------------------------------- #
CANDIDATES = {
    "logreg": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, C=0.6,
                                             class_weight="balanced")),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=300, min_samples_leaf=4, class_weight="balanced_subsample",
        n_jobs=-1, random_state=0),
    "hist_gbm": lambda: HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
        l2_regularization=0.8, random_state=0),
}


def cross_validate(make_model, X, y, folds=5) -> dict:
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    auc, ap, f1, brier = [], [], [], []
    for tr, va in skf.split(X, y):
        m = make_model()
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[va])[:, 1]
        auc.append(roc_auc_score(y[va], p))
        ap.append(average_precision_score(y[va], p))
        f1.append(f1_score(y[va], (p >= 0.5).astype(int)))
        brier.append(brier_score_loss(y[va], p))
    return {"roc_auc": float(np.mean(auc)), "roc_auc_std": float(np.std(auc)),
            "pr_auc": float(np.mean(ap)), "f1": float(np.mean(f1)),
            "brier": float(np.mean(brier))}


def train_and_register(X, y, names, reg: ModelRegistry, model_name="churn",
                       tags=None) -> tuple[str, dict]:
    ok, problems = validate(X, names, y)
    if not ok:
        raise ValueError("data validation failed:\n  - " + "\n  - ".join(problems))

    ds_hash = reg.hash_dataset(X, y)
    results = {}
    for cand, factory in CANDIDATES.items():
        results[cand] = cross_validate(factory, X, y)

    best = max(results, key=lambda k: results[k]["pr_auc"])
    model = CANDIDATES[best]()
    model.fit(X, y)
    mv = reg.register(
        model_name, model, metrics=results[best],
        params={"algorithm": best, "n_train": int(len(X)),
                "python": sys.version.split()[0], "platform": platform.system()},
        feature_names=names, dataset_hash=ds_hash,
        tags={**(tags or {}), "selected_from": ",".join(results)})
    return best, {"versions": mv, "cv": results}


# --------------------------------------------------------------------------- #
def promote(reg: ModelRegistry, name: str, challenger_v: int,
            X_shadow, y_shadow, min_gain: float = 0.005) -> tuple[bool, str]:
    """Champion/challenger gate evaluated on held-out shadow traffic."""
    chal, chal_mv = reg.load(name, version=challenger_v)
    p_c = chal.predict_proba(X_shadow)[:, 1]
    chal_ap = average_precision_score(y_shadow, p_c)

    try:
        champ, champ_mv = reg.load(name, stage="production")
    except KeyError:
        reg.transition(name, challenger_v, "production")
        return True, (f"no incumbent; v{challenger_v} promoted directly "
                      f"(shadow PR-AUC {chal_ap:.4f})")

    p_p = champ.predict_proba(X_shadow)[:, 1]
    champ_ap = average_precision_score(y_shadow, p_p)
    gain = chal_ap - champ_ap
    if gain >= min_gain:
        reg.transition(name, challenger_v, "production")
        return True, (f"v{challenger_v} promoted: shadow PR-AUC "
                      f"{chal_ap:.4f} vs champion v{champ_mv.version} "
                      f"{champ_ap:.4f} (+{gain:.4f})")
    reg.transition(name, challenger_v, "archived")
    return False, (f"v{challenger_v} rejected: shadow PR-AUC {chal_ap:.4f} vs "
                   f"champion v{champ_mv.version} {champ_ap:.4f} "
                   f"({gain:+.4f} < required +{min_gain})")


def model_card(mv, store_desc, slice_metrics) -> str:
    lines = [
        f"# Model Card - {mv.name} v{mv.version}",
        "",
        f"**Stage**: {mv.stage}  |  **Algorithm**: {mv.params['algorithm']}  "
        f"|  **Training rows**: {mv.params['n_train']:,}",
        f"**Dataset hash**: `{mv.dataset_hash}`  |  "
        f"**Artifact hash**: `{mv.artifact_hash}`  |  "
        f"**Parent**: v{mv.parent_version}",
        "",
        "## Intended use",
        "Rank active subscription customers by 90-day churn risk so retention",
        "can prioritise outreach. Not for pricing, credit or any adverse",
        "automated decision without a human in the loop.",
        "",
        "## Metrics (5-fold stratified CV)",
        "| metric | value |", "|---|---|",
    ]
    for k, v in mv.metrics.items():
        lines.append(f"| {k} | {v:.4f} |")
    lines += ["", "## Performance by slice", "| slice | n | ROC-AUC | churn rate |",
              "|---|---|---|---|"]
    for s, m in slice_metrics.items():
        lines.append(f"| {s} | {m['n']} | {m['auc']:.3f} | {m['rate']:.3f} |")
    lines += ["", "## Features", "| feature | source | description |", "|---|---|---|"]
    for r in store_desc.itertuples(index=False):
        lines.append(f"| `{r.feature}` | {r.source} | {r.description} |")
    lines += ["", "## Limitations",
              "- Trained on synthetic data; recalibrate before any real deployment.",
              "- Degrades under concept drift — see the drift-monitoring service.",
              "- NPS is missing for ~35% of customers and imputed as -1."]
    return "\n".join(lines)
