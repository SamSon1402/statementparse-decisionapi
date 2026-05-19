"""Feature builder.

Produces the canonical 18-feature vector consumed by the CASE scorer. The
same `build_features` function is used at training time (in
`scripts/train_case_model.py`) and at serving time — no train/serve skew.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date

import numpy as np

from decisionapi.schemas.transaction import EnrichedTransaction, TxnCategory

# ── feature ordering is part of the model contract ─────────────────────────
FEATURE_ORDER: tuple[str, ...] = (
    "avg_monthly_inflow_aed",
    "avg_monthly_outflow_aed",
    "inflow_volatility_cv",
    "months_of_statement_history",
    "pos_inflow_share",
    "cash_deposit_share",
    "salary_paying_indicator",
    "rent_paying_indicator",
    "nsf_count_3mo",
    "overdraft_count_3mo",
    "avg_end_of_month_balance",
    "min_balance",
    "balance_trend_slope",
    "large_inflow_count",
    "unique_counterparty_count",
    "top_counterparty_share",
    "transactions_per_month",
    "weekend_activity_ratio",
)


@dataclass(frozen=True, slots=True)
class FeatureVector:
    """Wrapper around the float32 vector consumed by ONNX."""

    values: np.ndarray  # shape (len(FEATURE_ORDER),)

    def __post_init__(self) -> None:
        if self.values.shape != (len(FEATURE_ORDER),):
            raise ValueError(
                f"expected shape ({len(FEATURE_ORDER)},), got {self.values.shape}"
            )

    def as_dict(self) -> dict[str, float]:
        return dict(zip(FEATURE_ORDER, self.values.tolist(), strict=True))


# ── helpers ────────────────────────────────────────────────────────────────
def _month_key(d: date) -> str:
    return d.strftime("%Y-%m")


def _safe_div(a: float, b: float) -> float:
    return a / b if b > 0 else 0.0


# ── canonical builder ──────────────────────────────────────────────────────
def build_features(txns: Iterable[EnrichedTransaction]) -> FeatureVector:
    txns = list(txns)
    if not txns:
        return FeatureVector(values=np.zeros(len(FEATURE_ORDER), dtype=np.float32))

    # ── month buckets
    inflows_by_month: dict[str, float] = defaultdict(float)
    outflows_by_month: dict[str, float] = defaultdict(float)
    end_balance_by_month: dict[str, float | None] = defaultdict(lambda: None)
    txn_count_by_month: Counter[str] = Counter()

    for t in txns:
        mk = _month_key(t.ts)
        amt = float(t.amount_aed)
        if amt > 0:
            inflows_by_month[mk] += amt
        else:
            outflows_by_month[mk] += abs(amt)
        if t.balance_after_aed is not None:
            end_balance_by_month[mk] = float(t.balance_after_aed)
        txn_count_by_month[mk] += 1

    months = sorted(set(inflows_by_month) | set(outflows_by_month))
    n_months = len(months)

    monthly_inflows = [inflows_by_month[m] for m in months]
    monthly_outflows = [outflows_by_month[m] for m in months]

    avg_in = float(np.mean(monthly_inflows)) if monthly_inflows else 0.0
    avg_out = float(np.mean(monthly_outflows)) if monthly_outflows else 0.0
    inflow_cv = (
        float(np.std(monthly_inflows) / np.mean(monthly_inflows))
        if avg_in > 0 and len(monthly_inflows) > 1
        else 0.0
    )

    # ── category shares
    total_inflow = sum(monthly_inflows) or 1.0
    pos_inflow = sum(
        float(t.amount_aed) for t in txns
        if t.amount_aed > 0 and t.category == TxnCategory.POS_INFLOW
    )
    cash_dep = sum(
        float(t.amount_aed) for t in txns
        if t.amount_aed > 0 and t.category == TxnCategory.CASH_DEPOSIT
    )
    salary_paying = 1.0 if any(t.category == TxnCategory.SALARY for t in txns) else 0.0
    rent_paying = 1.0 if any(t.category == TxnCategory.RENT for t in txns) else 0.0

    # ── risk events (3-month window from latest txn)
    if txns:
        latest = max(t.ts for t in txns)
        cutoff = date(latest.year, max(1, latest.month - 3), 1)
        nsf_3mo = sum(1 for t in txns if t.category == TxnCategory.NSF and t.ts >= cutoff)
        od_3mo = sum(1 for t in txns if t.category == TxnCategory.OVERDRAFT_FEE and t.ts >= cutoff)
    else:
        nsf_3mo = od_3mo = 0

    # ── balance trajectory
    eob = [end_balance_by_month[m] for m in months if end_balance_by_month[m] is not None]
    avg_eob = float(np.mean(eob)) if eob else 0.0
    min_balance = float(
        min((t.balance_after_aed for t in txns if t.balance_after_aed is not None),
            default=0)
    )
    if len(eob) >= 2:
        x = np.arange(len(eob))
        slope, _ = np.polyfit(x, eob, 1)
        balance_trend = float(slope)
    else:
        balance_trend = 0.0

    # ── counterparty / shape
    threshold_large = max(50_000.0, avg_in * 1.5)
    large_inflow = sum(1 for t in txns if t.amount_aed > 0 and float(t.amount_aed) >= threshold_large)
    counterparties = Counter(t.description.split()[0] for t in txns if t.amount_aed > 0)
    unique_cp = len(counterparties)
    top_cp_share = (
        max(counterparties.values()) / sum(counterparties.values())
        if counterparties else 0.0
    )

    txns_per_month = (
        float(np.mean(list(txn_count_by_month.values())))
        if txn_count_by_month else 0.0
    )
    weekend = sum(1 for t in txns if t.ts.weekday() in (5, 6))
    weekend_ratio = _safe_div(weekend, len(txns))

    return FeatureVector(values=np.array([
        avg_in,
        avg_out,
        inflow_cv,
        float(n_months),
        _safe_div(pos_inflow, total_inflow),
        _safe_div(cash_dep, total_inflow),
        salary_paying,
        rent_paying,
        float(nsf_3mo),
        float(od_3mo),
        avg_eob,
        min_balance,
        balance_trend,
        float(large_inflow),
        float(unique_cp),
        float(top_cp_share),
        txns_per_month,
        weekend_ratio,
    ], dtype=np.float32))
