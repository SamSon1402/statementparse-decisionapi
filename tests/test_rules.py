"""Tests for the business rules layer."""

from __future__ import annotations

from decimal import Decimal

import numpy as np

from decisionapi.config import get_settings
from decisionapi.pipeline.features import FEATURE_ORDER, FeatureVector
from decisionapi.pipeline.rules import (
    RuleContext,
    apply_outcomes_to_decision,
    evaluate,
    rule_ask_exceeds_3x_monthly,
    rule_no_pos_inflow,
    rule_short_history,
    rule_too_many_nsf,
)
from decisionapi.schemas.decision import Decision


def _ctx(**overrides: float) -> RuleContext:
    v = np.zeros(len(FEATURE_ORDER), dtype=np.float32)
    for k, val in overrides.items():
        v[FEATURE_ORDER.index(k)] = val
    return RuleContext(
        features=FeatureVector(values=v),
        requested_amount_aed=Decimal("100000"),
        tenor_months=12,
        pd_score=0.10,
        settings=get_settings(),
    )


def test_rule_too_many_nsf_fires_at_threshold() -> None:
    out = rule_too_many_nsf(_ctx(nsf_count_3mo=5))
    assert out is not None
    assert out.decision_override == Decision.DECLINE


def test_rule_too_many_nsf_silent_below_threshold() -> None:
    assert rule_too_many_nsf(_ctx(nsf_count_3mo=1)) is None


def test_rule_ask_exceeds_3x_inflow_caps() -> None:
    # avg_monthly = 20k, ask = 100k → 5× → cap at 60k
    out = rule_ask_exceeds_3x_monthly(_ctx(avg_monthly_inflow_aed=20_000))
    assert out is not None
    assert out.action == "CAP_AT_3X"
    assert out.cap_amount_aed == Decimal("60000.0")


def test_rule_ask_within_3x_silent() -> None:
    # 50k * 3 = 150k > 100k ask → silent
    assert rule_ask_exceeds_3x_monthly(_ctx(avg_monthly_inflow_aed=50_000)) is None


def test_rule_short_history_fires(monkeypatch) -> None:
    # Override the env var the conftest set to 1, so the rule has bite
    monkeypatch.setenv("DECISIONAPI_MIN_STATEMENT_MONTHS", "3")
    from decisionapi import config
    config.get_settings.cache_clear()
    out = rule_short_history(_ctx(months_of_statement_history=1))
    assert out is not None
    assert out.decision_override == Decision.DECLINE
    config.get_settings.cache_clear()


def test_rule_no_pos_inflow_silent_when_no_inflows_at_all() -> None:
    # avg_monthly_inflow_aed is 0 → rule shouldn't fire (no business yet)
    out = rule_no_pos_inflow(_ctx(pos_inflow_share=0.0, avg_monthly_inflow_aed=0))
    assert out is None


def test_rule_no_pos_inflow_fires_for_cash_business() -> None:
    out = rule_no_pos_inflow(
        _ctx(pos_inflow_share=0.0, avg_monthly_inflow_aed=80_000)
    )
    assert out is not None
    assert out.action == "NOTE"


def test_evaluate_returns_all_firing_rules() -> None:
    outcomes = evaluate(
        _ctx(
            nsf_count_3mo=5,
            months_of_statement_history=10,
            avg_monthly_inflow_aed=5_000,  # ask 100k vs 5k avg → cap
        )
    )
    # too_many_nsf + ask_exceeds + no_pos_inflow rule should fire here
    rules = {o.rule for o in outcomes}
    assert "TOO_MANY_NSF_3MO" in rules
    assert "ASK_EXCEEDS_3X_MONTHLY_INFLOW" in rules


def test_apply_outcomes_hard_decline_overrides_approval() -> None:
    outcomes = evaluate(_ctx(nsf_count_3mo=5, months_of_statement_history=10))
    decision, _amount, fired, _reasons = apply_outcomes_to_decision(
        Decision.APPROVE, Decimal("100000"), outcomes,
    )
    assert decision == Decision.DECLINE
    assert any(f.action == "HARD_DECLINE" for f in fired)


def test_apply_outcomes_cap_reduces_amount() -> None:
    outcomes = evaluate(_ctx(avg_monthly_inflow_aed=20_000, months_of_statement_history=10))
    decision, amount, _fired, _reasons = apply_outcomes_to_decision(
        Decision.APPROVE, Decimal("100000"), outcomes,
    )
    assert amount == Decimal("60000.0")
    assert decision == Decision.CONDITIONAL  # cap downgrades APPROVE → CONDITIONAL
