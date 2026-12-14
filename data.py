"""Synthetic B2B SaaS churn data with a controllable drifted 'next quarter'."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_customers(n=6000, seed=0, drift=0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.gamma(3.0, 7.0, n).clip(1, 96)
    contract = (rng.random(n) < (0.45 - 0.15 * drift)).astype(int)
    monthly = rng.normal(78 + 14 * drift, 26, n).clip(12, 400)
    total = monthly * tenure * rng.uniform(0.85, 1.1, n)
    logins90 = rng.gamma(2.6, 7.0, n).clip(0, 120)
    engagement_fall = rng.beta(2, 5 - 1.4 * drift, n)
    logins30 = (logins90 * (1 - engagement_fall)).clip(0, None)
    tickets = rng.poisson(1.1 + 1.5 * engagement_fall + 0.6 * drift, n)
    failures = rng.poisson(0.18 + 0.5 * drift, n)
    discount = rng.choice([0, 5, 10, 20], n, p=[.6, .2, .13, .07])
    nps = np.where(rng.random(n) < 0.35, -1, rng.integers(0, 11, n))

    # true churn mechanism
    z = (-2.4
         + 2.9 * engagement_fall
         + 0.26 * tickets
         + 0.55 * failures
         - 1.25 * contract
         - 0.022 * tenure
         + 0.0045 * monthly
         + 0.035 * discount
         - 0.07 * np.where(nps >= 0, nps, 5))
    if drift:
        # concept drift: contracts stop protecting, price sensitivity rises
        z += drift * (0.95 * contract + 0.010 * monthly - 1.1 * engagement_fall)
    p = 1 / (1 + np.exp(-z))
    churn = (rng.random(n) < p).astype(int)

    return pd.DataFrame({
        "customer_id": [f"C{i:06d}" for i in range(n)],
        "tenure_months": tenure.round(1),
        "monthly_charges": monthly.round(2),
        "total_charges": total.round(2),
        "support_tickets_90d": tickets,
        "logins_30d": logins30.round(1),
        "logins_90d_avg": logins90.round(1),
        "has_contract": contract,
        "payment_failures_90d": failures,
        "discount_pct": discount,
        "nps": nps,
        "churned": churn,
    })
