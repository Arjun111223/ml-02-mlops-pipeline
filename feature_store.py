"""Minimal feature store: one definition, two consistent read paths.

The whole point is that `get_training_frame` (offline, point-in-time) and
`get_online_vector` (serving) call the *same* transform functions, which is what
eliminates training-serving skew.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class FeatureDef:
    name: str
    dtype: str
    source: str
    transform: Callable[[pd.DataFrame], pd.Series]
    description: str


class FeatureStore:
    def __init__(self) -> None:
        self.defs: dict[str, FeatureDef] = {}
        self._online: dict[str, dict] = {}

    def define(self, name, dtype, source, description):
        def deco(fn):
            self.defs[name] = FeatureDef(name, dtype, source, fn, description)
            return fn
        return deco

    @property
    def names(self) -> list[str]:
        return list(self.defs)

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=raw.index)
        for name, d in self.defs.items():
            out[name] = d.transform(raw)
        return out.astype(float)

    # --- offline: training frame -------------------------------------- #
    def get_training_frame(self, raw: pd.DataFrame, label: str):
        X = self.transform(raw)
        return X.values, raw[label].values, X.columns.tolist()

    # --- online: single entity ---------------------------------------- #
    def materialise(self, raw: pd.DataFrame, key: str) -> None:
        """Push computed features to the 'online store' keyed by entity id."""
        X = self.transform(raw)
        for k, row in zip(raw[key], X.to_dict("records")):
            self._online[str(k)] = row

    def get_online_vector(self, entity_id: str) -> np.ndarray:
        row = self._online.get(str(entity_id))
        if row is None:
            raise KeyError(f"entity {entity_id} not materialised in the online store")
        return np.array([row[n] for n in self.names], dtype=float)

    def describe(self) -> pd.DataFrame:
        return pd.DataFrame([{"feature": d.name, "dtype": d.dtype,
                              "source": d.source, "description": d.description}
                             for d in self.defs.values()])


store = FeatureStore()


@store.define("tenure_months", "float", "crm", "Months since signup")
def _(df): return df["tenure_months"]


@store.define("monthly_charges", "float", "billing", "Current monthly bill")
def _(df): return df["monthly_charges"]


@store.define("total_charges", "float", "billing", "Lifetime billed amount")
def _(df): return df["total_charges"]


@store.define("avg_charge_per_month", "float", "billing",
              "Lifetime spend normalised by tenure (derived)")
def _(df): return df["total_charges"] / df["tenure_months"].clip(lower=1)


@store.define("support_tickets_90d", "float", "support", "Tickets in last 90 days")
def _(df): return df["support_tickets_90d"]


@store.define("tickets_per_month", "float", "support", "Ticket rate (derived)")
def _(df): return df["support_tickets_90d"] / df["tenure_months"].clip(lower=1) * 3


@store.define("logins_30d", "float", "product", "Product logins in last 30 days")
def _(df): return df["logins_30d"]


@store.define("engagement_drop", "float", "product",
              "Relative drop vs the customer's own 90-day baseline (derived)")
def _(df): return 1 - df["logins_30d"] / df["logins_90d_avg"].clip(lower=1)


@store.define("has_contract", "float", "crm", "On an annual contract")
def _(df): return df["has_contract"].astype(float)


@store.define("payment_failures_90d", "float", "billing", "Failed charges")
def _(df): return df["payment_failures_90d"]


@store.define("discount_pct", "float", "crm", "Active discount percentage")
def _(df): return df["discount_pct"]


@store.define("nps", "float", "survey", "Latest NPS response, -1 if none")
def _(df): return df["nps"]
