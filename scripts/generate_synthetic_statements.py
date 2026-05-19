"""Generate synthetic SME bank statements for training + sample PDFs.

Produces three concentric outputs:
- `data/synthetic/statements.parquet` — one row per merchant, embedded txn list
- `data/synthetic/features.parquet` — per-merchant feature matrix + label
- `data/synthetic/sample_text/{name}.txt` — three named statements as text
   (used by `generate_sample_pdf.py` to make the demo PDFs)

Each merchant gets a behavior profile (`healthy`, `marginal`, `risky`) drawn
from a fixed prior. The ground-truth label `defaulted` follows that profile
with noise — that's what the CASE model learns.
"""

from __future__ import annotations

import json
import os
import random
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from decisionapi.pipeline.enricher import enrich  # noqa: E402
from decisionapi.pipeline.features import build_features  # noqa: E402
from decisionapi.schemas.statement import ParsedStatement, StatementMeta  # noqa: E402
from decisionapi.schemas.transaction import Transaction  # noqa: E402

SECTORS = ["Retail", "F&B", "Logistics", "Tech", "Healthcare", "Construction"]
HOLDERS = [
    "Al Madina Foods LLC", "Pearl Logistics FZE", "Royal Tech Trading",
    "Salam Medical Center", "Gulf Construction Co", "Star Retail Stores",
    "Emaar Trading LLC", "Dar Catering Services",
]

BEHAVIORS = {
    "healthy": {
        "weight": 0.65, "pos_per_week": (3, 6), "monthly_inflow": (60_000, 220_000),
        "salary_prob": 0.95, "rent_prob": 0.85, "nsf_per_month": 0.05,
        "overdraft_per_month": 0.02, "default_prob": 0.05, "volatility_cv": 0.18,
    },
    "marginal": {
        "weight": 0.25, "pos_per_week": (1, 3), "monthly_inflow": (20_000, 80_000),
        "salary_prob": 0.70, "rent_prob": 0.60, "nsf_per_month": 0.4,
        "overdraft_per_month": 0.25, "default_prob": 0.30, "volatility_cv": 0.35,
    },
    "risky": {
        "weight": 0.10, "pos_per_week": (0, 2), "monthly_inflow": (5_000, 35_000),
        "salary_prob": 0.30, "rent_prob": 0.25, "nsf_per_month": 1.2,
        "overdraft_per_month": 0.8, "default_prob": 0.75, "volatility_cv": 0.60,
    },
}


def _pick_behavior() -> str:
    return random.choices(list(BEHAVIORS), weights=[b["weight"] for b in BEHAVIORS.values()])[0]


def _synth_one(idx: int, behavior: str, as_of: date, months: int = 6) -> dict:
    cfg = BEHAVIORS[behavior]
    start = as_of - timedelta(days=months * 30)

    holder = random.choice(HOLDERS)
    sector = random.choice(SECTORS)
    account = f"AE03{random.randint(1000000000, 9999999999)}"
    masked = "*" * (len(account) - 4) + account[-4:]
    monthly_target = float(np.random.uniform(*cfg["monthly_inflow"]))

    txns: list[Transaction] = []
    balance = float(np.random.uniform(monthly_target * 0.3, monthly_target * 0.9))
    opening = balance

    for week_idx in range(months * 4):
        ts_base = start + timedelta(weeks=week_idx)

        # POS inflows
        n_pos = random.randint(*cfg["pos_per_week"])
        weekly_amt = (monthly_target / 4.0) * float(np.random.normal(1.0, cfg["volatility_cv"]))
        per_txn = max(50.0, weekly_amt / max(1, n_pos))
        for _ in range(n_pos):
            day_offset = random.randint(0, 6)
            amt = round(per_txn * float(np.random.uniform(0.7, 1.4)), 2)
            balance += amt
            txns.append(Transaction(
                ts=ts_base + timedelta(days=day_offset),
                description=f"POS Settlement Square M{idx:04d}",
                amount_aed=round(amt, 2),
                balance_after_aed=round(balance, 2),
            ))

        # weekly NSF / overdraft sprinkles
        if random.random() < cfg["nsf_per_month"] / 4:
            fee = round(random.uniform(50, 250), 2)
            balance -= fee
            txns.append(Transaction(
                ts=ts_base + timedelta(days=random.randint(0, 6)),
                description="NSF Returned Cheque Fee",
                amount_aed=-fee,
                balance_after_aed=round(balance, 2),
            ))
        if random.random() < cfg["overdraft_per_month"] / 4:
            fee = round(random.uniform(100, 400), 2)
            balance -= fee
            txns.append(Transaction(
                ts=ts_base + timedelta(days=random.randint(0, 6)),
                description="Overdraft Fee",
                amount_aed=-fee,
                balance_after_aed=round(balance, 2),
            ))

        # monthly payroll & rent
        if week_idx % 4 == 3:
            if random.random() < cfg["salary_prob"]:
                payroll = round(random.uniform(8_000, 35_000), 2)
                balance -= payroll
                txns.append(Transaction(
                    ts=ts_base + timedelta(days=2),
                    description="Salary WPS Payroll",
                    amount_aed=-payroll,
                    balance_after_aed=round(balance, 2),
                ))
            if random.random() < cfg["rent_prob"]:
                rent = round(random.uniform(3_000, 25_000), 2)
                balance -= rent
                txns.append(Transaction(
                    ts=ts_base + timedelta(days=4),
                    description="Rent Ejari Tenancy",
                    amount_aed=-rent,
                    balance_after_aed=round(balance, 2),
                ))
            # utilities
            if random.random() < 0.85:
                util = round(random.uniform(200, 2_500), 2)
                balance -= util
                txns.append(Transaction(
                    ts=ts_base + timedelta(days=5),
                    description="DEWA Utility Bill",
                    amount_aed=-util,
                    balance_after_aed=round(balance, 2),
                ))

    txns.sort(key=lambda t: t.ts)
    closing = balance

    label = 1 if random.random() < cfg["default_prob"] else 0

    return {
        "id": f"M{idx:06d}",
        "holder": holder,
        "sector": sector,
        "behavior": behavior,
        "account_masked": masked,
        "statement_from": start.isoformat(),
        "statement_to": as_of.isoformat(),
        "opening_balance": round(opening, 2),
        "closing_balance": round(closing, 2),
        "txns_json": json.dumps([
            {
                "ts": t.ts.isoformat(),
                "description": t.description,
                "amount_aed": float(t.amount_aed),
                "balance_after_aed": float(t.balance_after_aed or 0),
            }
            for t in txns
        ]),
        "defaulted": label,
    }


def _row_to_parsed(row: dict) -> ParsedStatement:
    raw_txns = json.loads(row["txns_json"])
    txns = [
        Transaction(
            ts=date.fromisoformat(t["ts"]),
            description=t["description"],
            amount_aed=t["amount_aed"],
            balance_after_aed=t["balance_after_aed"],
        )
        for t in raw_txns
    ]
    meta = StatementMeta(
        account_number_masked=row["account_masked"],
        account_holder=row["holder"],
        statement_from=date.fromisoformat(row["statement_from"]),
        statement_to=date.fromisoformat(row["statement_to"]),
        opening_balance_aed=row["opening_balance"],
        closing_balance_aed=row["closing_balance"],
    )
    return ParsedStatement(meta=meta, transactions=txns)


def main(n: int = 5_000, out_dir: Path = Path("data/synthetic")) -> None:
    seed = int(os.environ.get("DECISIONAPI_SEED", "42"))
    random.seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    as_of = date.today()
    print(f"[gen] synthesizing {n} statements (seed={seed})…")

    rows: list[dict] = []
    feature_rows: list[dict] = []
    for i in range(n):
        b = _pick_behavior()
        row = _synth_one(i, b, as_of)
        rows.append(row)

        parsed = _row_to_parsed(row)
        enriched = enrich(parsed)
        fv = build_features(enriched.transactions)
        feature_rows.append({**fv.as_dict(), "defaulted": row["defaulted"], "id": row["id"]})

        if (i + 1) % 500 == 0:
            print(f"[gen] {i + 1}…")

    statements_df = pd.DataFrame(rows).drop(columns=["txns_json"])
    statements_df.to_parquet(out_dir / "statements.parquet", index=False)

    features_df = pd.DataFrame(feature_rows)
    features_df.to_parquet(out_dir / "features.parquet", index=False)
    print(f"[gen] features shape: {features_df.shape}")

    # named sample text statements for the PDF generator
    samples_dir = out_dir / "sample_text"
    samples_dir.mkdir(parents=True, exist_ok=True)
    samples = [
        ("healthy_fnb",    "healthy"),
        ("marginal_retail","marginal"),
        ("risky_logistics","risky"),
    ]
    for name, beh in samples:
        row = _synth_one(99000 + hash(name) % 1000, beh, as_of, months=6)
        (samples_dir / f"{name}.txns.json").write_text(
            json.dumps({
                "meta": {
                    k: row[k] for k in
                    ("holder", "account_masked", "statement_from", "statement_to",
                     "opening_balance", "closing_balance")
                },
                "txns": json.loads(row["txns_json"]),
            }, indent=2)
        )
        print(f"[gen] sample: {name} ({beh})")

    print(f"[gen] ✅ wrote {n} statements to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
