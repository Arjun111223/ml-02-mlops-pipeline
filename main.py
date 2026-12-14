"""Drive the full MLOps lifecycle: validate -> train -> register -> shadow ->
promote -> serve -> model card."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from data import make_customers
from feature_store import store
from pipeline import model_card, promote, train_and_register, validate
from registry import ModelRegistry


def slice_metrics(model, X, y, raw):
    out = {}
    slices = {
        "annual contract": raw.has_contract == 1,
        "month-to-month": raw.has_contract == 0,
        "tenure < 12m": raw.tenure_months < 12,
        "tenure >= 36m": raw.tenure_months >= 36,
        "no NPS response": raw.nps < 0,
    }
    for name, mask in slices.items():
        m = mask.values
        if m.sum() < 30 or len(np.unique(y[m])) < 2:
            continue
        p = model.predict_proba(X[m])[:, 1]
        out[name] = {"n": int(m.sum()), "auc": roc_auc_score(y[m], p),
                     "rate": float(y[m].mean())}
    return out


def main() -> None:
    root = Path("registry")
    if root.exists():
        shutil.rmtree(root)
    reg = ModelRegistry(root)

    print("FEATURE STORE")
    print(store.describe().to_string(index=False))
    print()

    # ---------------- Q1: first model ---------------- #
    raw = make_customers(n=6000, seed=0)
    X, y, names = store.get_training_frame(raw, "churned")
    Xtr, Xsh, ytr, ysh, raw_tr, raw_sh = train_test_split(
        X, y, raw, test_size=0.25, stratify=y, random_state=0)

    ok, problems = validate(Xtr, names, ytr)
    print(f"DATA VALIDATION: {'PASS' if ok else 'FAIL ' + str(problems)} "
          f"({len(Xtr):,} rows, churn rate {ytr.mean():.3f})\n")

    print("TRAINING - model selection by 5-fold CV PR-AUC")
    best, info = train_and_register(Xtr, ytr, names, reg, tags={"quarter": "Q1"})
    for cand, m in info["cv"].items():
        star = " <- selected" if cand == best else ""
        print(f"  {cand:16s} roc_auc {m['roc_auc']:.4f}±{m['roc_auc_std']:.4f} "
              f"pr_auc {m['pr_auc']:.4f} brier {m['brier']:.4f}{star}")

    okp, msg = promote(reg, "churn", 1, Xsh, ysh)
    print(f"\nPROMOTION: {msg}")

    # ---------------- Q2: retrain on fresher data ---------------- #
    print("\n--- next quarter: retrain on fresher data ---")
    raw2 = make_customers(n=6000, seed=7)
    X2, y2, _ = store.get_training_frame(raw2, "churned")
    best2, info2 = train_and_register(X2, y2, names, reg, tags={"quarter": "Q2"})
    print(f"  challenger v2 selected: {best2}")
    okp2, msg2 = promote(reg, "churn", 2, Xsh, ysh)
    print(f"PROMOTION: {msg2}")

    # ---------------- Q3: a deliberately worse challenger ---------------- #
    print("\n--- a degraded challenger must be rejected ---")
    small = make_customers(n=400, seed=21)
    X3, y3, _ = store.get_training_frame(small, "churned")
    best3, _ = train_and_register(X3, y3, names, reg, tags={"quarter": "Q3-small"})
    okp3, msg3 = promote(reg, "churn", 3, Xsh, ysh)
    print(f"PROMOTION: {msg3}")

    # ---------------- registry state ---------------- #
    print("\nREGISTRY")
    print(f"  {'ver':>3} {'stage':12s} {'alg':16s} {'pr_auc':>7} "
          f"{'dataset':>10} {'artifact':>18}")
    for mv in reg.history("churn"):
        print(f"  {mv.version:3d} {mv.stage:12s} {mv.params['algorithm']:16s} "
              f"{mv.metrics['pr_auc']:7.4f} {mv.dataset_hash:>10} "
              f"{mv.artifact_hash:>18}")

    # ---------------- serving ---------------- #
    prod, prod_mv = reg.load("churn", stage="production")
    print(f"\nSERVING production model v{prod_mv.version} "
          f"(integrity verified against {prod_mv.artifact_hash})")

    store.materialise(raw_sh, key="customer_id")
    t0 = time.perf_counter()
    ids = raw_sh.customer_id.values[:5]
    for cid in ids:
        vec = store.get_online_vector(cid).reshape(1, -1)
        p = prod.predict_proba(vec)[0, 1]
        print(f"  {cid}  churn_risk={p:.3f}  "
              f"{'ACT' if p > 0.5 else 'monitor'}")
    print(f"  online feature lookup + score: "
          f"{(time.perf_counter()-t0)/len(ids)*1000:.2f} ms/customer")

    # training/serving parity check
    offline = prod.predict_proba(store.transform(raw_sh).values[:5])[:, 1]
    online = np.array([prod.predict_proba(
        store.get_online_vector(c).reshape(1, -1))[0, 1] for c in ids])
    skew = float(np.abs(offline - online).max())
    print(f"  training/serving skew (max |offline-online|): {skew:.2e} "
          f"{'PARITY OK' if skew < 1e-9 else 'SKEW DETECTED'}")

    # ---------------- model card ---------------- #
    # tamper detection: corrupt the artifact on disk and reload
    art = root / f"churn-v{prod_mv.version}.pkl"
    good = art.read_bytes()
    art.write_bytes(good[:-1] + bytes([good[-1] ^ 0x01]))
    try:
        reg.load("churn", stage="production")
        print("  INTEGRITY CHECK FAILED TO FIRE")
    except RuntimeError as exc:
        print(f"  tamper test: {exc}")
    art.write_bytes(good)

    card = model_card(prod_mv, store.describe(),
                      slice_metrics(prod, Xsh, ysh, raw_sh))
    Path("MODEL_CARD.md").write_text(card, encoding="utf-8")
    print("\nModel card written to MODEL_CARD.md")
    print("\n".join(card.splitlines()[:6]))


if __name__ == "__main__":
    main()
