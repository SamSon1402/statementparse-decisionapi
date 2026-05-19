"""Prometheus metrics. One histogram per pipeline stage plus a decision counter."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

registry = CollectorRegistry()

# ── pipeline stages ────────────────────────────────────────────────────────
stage_latency_seconds = Histogram(
    "decisionapi_stage_latency_seconds",
    "Latency of each pipeline stage.",
    labelnames=("stage",),  # dex_parser | dex_enricher | case_scorer | tars_explainer
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
    registry=registry,
)

end_to_end_latency_seconds = Histogram(
    "decisionapi_end_to_end_latency_seconds",
    "Total time from request received to response sent.",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    registry=registry,
)

# ── decisions ──────────────────────────────────────────────────────────────
decisions_total = Counter(
    "decisionapi_decisions_total",
    "Total decisions emitted, by outcome.",
    labelnames=("decision",),  # APPROVE | CONDITIONAL | DECLINE
    registry=registry,
)

declined_amount_aed = Counter(
    "decisionapi_declined_amount_aed_total",
    "Cumulative requested amount that was declined (AED).",
    registry=registry,
)

approved_amount_aed = Counter(
    "decisionapi_approved_amount_aed_total",
    "Cumulative approved amount (AED).",
    registry=registry,
)

# ── errors ─────────────────────────────────────────────────────────────────
parse_errors_total = Counter(
    "decisionapi_parse_errors_total",
    "PDFs that failed to parse, by reason.",
    labelnames=("reason",),
    registry=registry,
)

# ── model meta ─────────────────────────────────────────────────────────────
model_loaded_info = Gauge(
    "decisionapi_model_loaded",
    "1 if the CASE model is loaded and ready.",
    labelnames=("version",),
    registry=registry,
)
