# End-to-End MLOps Pipeline — Feature Store, Registry, Champion/Challenger

The production lifecycle around a churn model, not just the model.

## Components
**Feature store** — 12 features declared once with source + description; the offline
training path and the online serving path call the *same* transform functions.
Measured training/serving skew: **1.11e-16 (exact parity)**.

**Data validation gate** — nulls, infinities, zero-variance columns, negative values
in non-negative fields, label-rate bounds, >5% duplicate-row canary. A bad dataset
fails the build before a model is ever trained.

**Automated model selection** — logistic regression / random forest / HistGradientBoosting
compared on 5-fold stratified CV, ranked by PR-AUC, with Brier score tracked for calibration.

**Model registry** — versioning, lineage (`parent_version`), SHA-256 content hashes of
both the dataset and the artifact, stage transitions (`none → staging → production → archived`),
and a single-production-version invariant.

**Champion/challenger promotion** — challengers are scored on held-out shadow traffic
and promoted only on a minimum PR-AUC gain.

**Model card** — auto-generated with metrics, feature lineage, **per-slice performance**
(contract type, tenure bands, missing-NPS cohort) and stated limitations.

## Lifecycle demonstrated
```
v1  logreg         PR-AUC 0.379   -> promoted (no incumbent)
v2  logreg         PR-AUC 0.390   -> PROMOTED  shadow 0.4457 vs 0.4370 (+0.0087)
v3  random_forest  PR-AUC 0.363   -> REJECTED  shadow 0.3478 vs 0.4457 (-0.0979)
```
Serving: **1.7 ms** per customer (online feature lookup + score).

**Integrity check:** flipping one bit of the stored artifact is caught on load —
`integrity check failed for churn v2: artifact hash does not match the registry record`.

## Run
```
python main.py      # writes MODEL_CARD.md
```
