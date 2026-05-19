# StatementParse → DecisionAPI

> End-to-end credit decisioning service. Bank statement PDF in, structured
> credit decision with explainability out. Built around the DEX → CASE →
> TARS pipeline pattern that Orbii's model lineup uses.

`statementparse-decisionapi` is a FastAPI service that ingests an SME bank
statement (PDF or pre-parsed JSON), runs it through a four-stage pipeline, and
returns a credit decision (`APPROVE` / `CONDITIONAL` / `DECLINE`) with a
calibrated probability of default, SHAP-based feature attributions, and the
business-rule reasons that fired.

---

## The pipeline

```
   PDF / JSON                                                     decision JSON
       │                                                                ▲
       ▼                                                                │
 ┌──────────────────┐   ┌──────────────────┐   ┌──────────────┐   ┌──────────────┐
 │  DEX-Parser      │──▶│  DEX-Enricher    │──▶│  CASE-Scorer │──▶│ TARS-Explain │
 │  (pdfplumber +   │   │  (categorize,    │   │  (GBM → ONNX │   │  (SHAP +     │
 │   regex grammar) │   │   feature build) │   │   inference) │   │   rules layer)│
 └──────────────────┘   └──────────────────┘   └──────────────┘   └──────────────┘
       ~120ms                  ~5ms                ~3ms                ~8ms
```

| Stage | Module                                            | Output                                                |
| ----- | ------------------------------------------------- | ----------------------------------------------------- |
| DEX   | `decisionapi.pipeline.parser`                     | List of `Transaction` from raw bytes                  |
| DEX   | `decisionapi.pipeline.enricher`                   | Categorized transactions + 18-feature vector           |
| CASE  | `decisionapi.pipeline.scorer` (ONNX)              | PD score ∈ [0, 1], approve/decline raw label           |
| TARS  | `decisionapi.pipeline.explainer` (SHAP + rules)   | Top-5 SHAP attributions + business-rule reasons        |

Each stage is independent — easy to A/B test or replace (e.g. swap the
parser for a PaddleOCR variant on scanned statements without touching CASE).

---

## What's in this repo

| Layer            | Stack                                                    |
| ---------------- | -------------------------------------------------------- |
| API              | FastAPI · Pydantic v2 · multipart upload                 |
| PDF parsing      | pdfplumber + a small regex grammar for Emirates NBD-style statements |
| ML serving       | scikit-learn GradientBoosting → skl2onnx → onnxruntime    |
| Explainability   | SHAP TreeExplainer on the original sklearn pickle         |
| Business rules   | Composable rule layer over the model output               |
| Observability    | Prometheus exporter (`/metrics`) · structlog JSON         |
| Packaging        | Multi-stage Dockerfile · docker-compose dev stack         |
| Orchestration    | K8s Deployment + HPA + ServiceMonitor                      |
| CI               | GitHub Actions: lint · pytest · build · k8s validate      |
| Tests            | pytest with httpx async client + parser unit tests         |

---

## Quickstart — 60 seconds

```bash
# 1. Install
make install

# 2. Generate synthetic statements, train CASE model (sklearn → ONNX), build sample PDF
make bootstrap

# 3. Run the API
make run
# → http://localhost:8000/docs

# 4. Score a statement PDF
curl -X POST http://localhost:8000/v1/decisions/pdf \
     -F "statement=@data/samples/healthy_fnb.pdf" \
     -F "requested_amount_aed=180000" \
     -F "tenor_months=12" | jq .
```

Full stack via docker-compose:

```bash
docker compose up -d
# API:        http://localhost:8000/docs
# Prometheus: http://localhost:9090
# Grafana:    http://localhost:3000
```

---

## Key endpoints

```
POST /v1/decisions/pdf       Upload a statement PDF + loan ask → full decision
POST /v1/decisions/score     Score a pre-parsed transaction list (JSON)
POST /v1/parse               DEX-Parser only — returns raw + categorized txns
GET  /health                 Liveness
GET  /ready                  Readiness (model loaded, SHAP loaded)
GET  /metrics                Prometheus exposition
```

OpenAPI / Swagger UI auto-rendered at `/docs`.

---

## Sample decision payload

```json
{
  "decision": "CONDITIONAL",
  "pd_score": 0.184,
  "approval_probability": 0.816,
  "requested_amount_aed": 180000,
  "max_approved_amount_aed": 120000,
  "reasons": [
    {"code": "STRONG_POS_INFLOW",  "weight":  0.241, "type": "POSITIVE"},
    {"code": "STABLE_CASHFLOW",    "weight":  0.198, "type": "POSITIVE"},
    {"code": "RECENT_NSF",         "weight": -0.115, "type": "NEGATIVE"},
    {"code": "HIGH_ASK_VS_INFLOW", "weight": -0.092, "type": "NEGATIVE"}
  ],
  "shap_attributions": [
    {"feature": "avg_monthly_inflow_aed",  "value":  62400.0, "shap": +0.241},
    {"feature": "pos_inflow_share",        "value":  0.78,    "shap": +0.198},
    {"feature": "nsf_count_3mo",           "value":  1.0,     "shap": -0.115},
    {"feature": "inflow_volatility_cv",    "value":  0.32,    "shap": -0.054}
  ],
  "rules_fired": [
    {"rule": "ASK_EXCEEDS_3X_MONTHLY_INFLOW", "action": "CAP_AT_3X"}
  ],
  "trace_id": "01JCWX2K9ABRT7E4DJ2P8H3V5Y",
  "model_version": "case-gbm-0.4.0",
  "pipeline_latency_ms": {
    "dex_parser": 121,
    "dex_enricher": 4,
    "case_scorer": 3,
    "tars_explainer": 8,
    "total": 136
  }
}
```

---

## Architecture decisions

- **pdfplumber for PDF**, not raw PyPDF. pdfplumber handles tabular layouts
  (statements are tables) without us hand-rolling a tokenizer. For scanned
  PDFs swap in a PaddleOCR adapter — the parser interface stays the same.
- **GradientBoosting over deep learning.** Tabular features, calibration
  matters for credit decisions, SHAP works natively on trees. A 200-tree GBM
  hits sub-3 ms on CPU and beats deep models for this data size.
- **Ship both `.onnx` and `.pkl`.** ONNX for the hot path (3 ms inference),
  sklearn pickle for SHAP. The pickle is also useful for retraining without
  needing to reimplement the model from scratch.
- **Business rules layer.** ML alone is not enough for credit decisions —
  regulators and risk committees insist on hard rules (NSF cliffs, max
  exposure caps, blacklists). The `RulesEngine` runs *alongside* the ML
  score, can override it, and contributes to the explanation payload.
- **Stateless service.** No DB. Decisions are returned in the response and
  emitted as structured JSON logs for downstream audit pipelines. Keeps the
  service horizontally trivial to scale.

---

## Repository layout

```
src/decisionapi/
├── main.py                 FastAPI app factory + lifespan
├── config.py               pydantic-settings, 12-factor env vars
├── api/
│   ├── deps.py             DI (parser, enricher, scorer, explainer)
│   └── routes/
│       ├── health.py
│       └── decisions.py    POST /pdf, POST /score, POST /parse
├── core/
│   ├── logging.py          structlog JSON
│   └── metrics.py          Prometheus counters/histograms per stage
├── pipeline/
│   ├── parser.py           DEX: pdfplumber → list[Transaction]
│   ├── enricher.py         DEX: rule-based categorization
│   ├── features.py         CASE: 18-feature vector from enriched txns
│   ├── scorer.py           CASE: ONNX runtime + threshold
│   ├── explainer.py        TARS: SHAP attributions
│   └── rules.py            Business rules layer (hard fails + caps)
└── schemas/                Pydantic v2 models

scripts/
├── generate_synthetic_statements.py   Synthetic transaction histories
├── train_case_model.py                GBM → ONNX + SHAP background data
└── generate_sample_pdf.py             reportlab → realistic Emirates NBD PDF

tests/                      pytest + httpx async client
.github/workflows/ci.yml
k8s/                        Deployment + Service + HPA + ServiceMonitor
```

---

## Tests

```bash
make test       # pytest
make lint       # ruff
make coverage   # pytest --cov=src/decisionapi
```

---

## Authoring

Built by **Sam (samson1402)** as a portfolio piece for Orbii's AI Product
Engineer role. Pairs with `loanbook-sentinel` (real-time portfolio monitoring)
and `featureforge-gcc` (MLOps + drift detection) to cover the full credit
infrastructure surface.
