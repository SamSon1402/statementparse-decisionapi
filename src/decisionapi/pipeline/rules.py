"""Business rules layer.

ML alone is not enough for credit decisions — regulators and risk committees
need deterministic guardrails that fire *alongside* the model. The
`RulesEngine` runs after the ML score and can:

- HARD-DECLINE the loan regardless of PD (e.g. too many NSF in 3 months).
- CAP the approved amount (e.g. no more than 3× monthly inflow).
- Emit `ReasonCode`s that make it into the response payload for the UI to
  show to the applicant or relationship manager.

Each rule is a small function: `(features, request) -> RuleOutcome | None`.
Adding a new rule is one function + one import.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal

from decisionapi.config import Settings
from decisionapi.pipeline.features import FEATURE_ORDER, FeatureVector
from decisionapi.schemas.decision import Decision, ReasonCode, ReasonType, RuleFired


@dataclass
class RuleContext:
    features: FeatureVector
    requested_amount_aed: Decimal
    tenor_months: int
    pd_score: float
    settings: Settings

    def feat(self, name: str) -> float:
        idx = FEATURE_ORDER.index(name)
        return float(self.features.values[idx])


@dataclass
class RuleOutcome:
    rule: str
    action: str                      # CAP_AT_3X | HARD_DECLINE | NOTE
    decision_override: Decision | None = None
    cap_amount_aed: Decimal | None = None
    reason: ReasonCode | None = None


Rule = Callable[[RuleContext], RuleOutcome | None]


# ── individual rules ────────────────────────────────────────────────────────
def rule_too_many_nsf(ctx: RuleContext) -> RuleOutcome | None:
    nsf = ctx.feat("nsf_count_3mo")
    if nsf >= ctx.settings.max_nsf_3mo:
        return RuleOutcome(
            rule="TOO_MANY_NSF_3MO",
            action="HARD_DECLINE",
            decision_override=Decision.DECLINE,
            reason=ReasonCode(code="HARD_FAIL_NSF", weight=-1.0, type=ReasonType.HARD_FAIL),
        )
    return None


def rule_ask_exceeds_3x_monthly(ctx: RuleContext) -> RuleOutcome | None:
    avg_in = ctx.feat("avg_monthly_inflow_aed")
    if avg_in <= 0:
        return None
    multiple = float(ctx.requested_amount_aed) / avg_in
    if multiple > ctx.settings.max_approved_multiple:
        cap = Decimal(str(round(avg_in * ctx.settings.max_approved_multiple, 2)))
        return RuleOutcome(
            rule="ASK_EXCEEDS_3X_MONTHLY_INFLOW",
            action="CAP_AT_3X",
            cap_amount_aed=cap,
            reason=ReasonCode(
                code="HIGH_ASK_VS_INFLOW",
                weight=-round(min(0.4, (multiple - ctx.settings.max_approved_multiple) / 10), 3),
                type=ReasonType.CAP,
            ),
        )
    return None


def rule_short_history(ctx: RuleContext) -> RuleOutcome | None:
    months = ctx.feat("months_of_statement_history")
    if months < ctx.settings.min_statement_months:
        return RuleOutcome(
            rule="INSUFFICIENT_HISTORY",
            action="HARD_DECLINE",
            decision_override=Decision.DECLINE,
            reason=ReasonCode(code="HARD_FAIL_HISTORY", weight=-1.0, type=ReasonType.HARD_FAIL),
        )
    return None


def rule_no_pos_inflow(ctx: RuleContext) -> RuleOutcome | None:
    pos_share = ctx.feat("pos_inflow_share")
    avg_in = ctx.feat("avg_monthly_inflow_aed")
    # Pure cash-deposit businesses are a known risk in the GCC SME segment.
    if avg_in > 0 and pos_share < 0.05:
        return RuleOutcome(
            rule="NO_POS_INFLOW_REVENUE",
            action="NOTE",
            reason=ReasonCode(code="NO_DIGITAL_REVENUE", weight=-0.08, type=ReasonType.NEGATIVE),
        )
    return None


# ── engine ─────────────────────────────────────────────────────────────────
_DEFAULT_RULES: list[Rule] = [
    rule_too_many_nsf,
    rule_short_history,
    rule_ask_exceeds_3x_monthly,
    rule_no_pos_inflow,
]


def evaluate(ctx: RuleContext, rules: list[Rule] | None = None) -> list[RuleOutcome]:
    """Return all rules that fired."""
    out: list[RuleOutcome] = []
    for r in rules or _DEFAULT_RULES:
        result = r(ctx)
        if result is not None:
            out.append(result)
    return out


def apply_outcomes_to_decision(
    base_decision: Decision,
    base_amount: Decimal,
    outcomes: list[RuleOutcome],
) -> tuple[Decision, Decimal, list[RuleFired], list[ReasonCode]]:
    """Fold rule outcomes into the final decision."""
    decision = base_decision
    amount = base_amount
    fired: list[RuleFired] = []
    reasons: list[ReasonCode] = []
    for o in outcomes:
        fired.append(RuleFired(rule=o.rule, action=o.action))
        if o.decision_override is not None:
            decision = o.decision_override
        if o.cap_amount_aed is not None and o.cap_amount_aed < amount:
            amount = o.cap_amount_aed
            if decision == Decision.APPROVE:
                decision = Decision.CONDITIONAL
        if o.reason is not None:
            reasons.append(o.reason)
    return decision, amount, fired, reasons
