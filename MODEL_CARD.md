# Model Card - churn v2

**Stage**: production  |  **Algorithm**: logreg  |  **Training rows**: 6,000
**Dataset hash**: `6854409c0ffe12dd`  |  **Artifact hash**: `d22d51cd6b6b3c5c`  |  **Parent**: v1

## Intended use
Rank active subscription customers by 90-day churn risk so retention
can prioritise outreach. Not for pricing, credit or any adverse
automated decision without a human in the loop.

## Metrics (5-fold stratified CV)
| metric | value |
|---|---|
| roc_auc | 0.7652 |
| roc_auc_std | 0.0175 |
| pr_auc | 0.3897 |
| f1 | 0.4173 |
| brier | 0.1973 |

## Performance by slice
| slice | n | ROC-AUC | churn rate |
|---|---|---|---|
| annual contract | 673 | 0.761 | 0.067 |
| month-to-month | 827 | 0.708 | 0.244 |
| tenure < 12m | 383 | 0.771 | 0.191 |
| tenure >= 36m | 167 | 0.787 | 0.096 |
| no NPS response | 520 | 0.819 | 0.138 |

## Features
| feature | source | description |
|---|---|---|
| `tenure_months` | crm | Months since signup |
| `monthly_charges` | billing | Current monthly bill |
| `total_charges` | billing | Lifetime billed amount |
| `avg_charge_per_month` | billing | Lifetime spend normalised by tenure (derived) |
| `support_tickets_90d` | support | Tickets in last 90 days |
| `tickets_per_month` | support | Ticket rate (derived) |
| `logins_30d` | product | Product logins in last 30 days |
| `engagement_drop` | product | Relative drop vs the customer's own 90-day baseline (derived) |
| `has_contract` | crm | On an annual contract |
| `payment_failures_90d` | billing | Failed charges |
| `discount_pct` | crm | Active discount percentage |
| `nps` | survey | Latest NPS response, -1 if none |

## Limitations
- Trained on synthetic data; recalibrate before any real deployment.
- Degrades under concept drift — see the drift-monitoring service.
- NPS is missing for ~35% of customers and imputed as -1.