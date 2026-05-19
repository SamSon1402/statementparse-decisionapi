"""Generate sample Emirates NBD-style bank statement PDFs.

Reads `data/synthetic/sample_text/*.txns.json` (written by the synthetic data
generator) and emits readable PDFs to `data/samples/`. The layout deliberately
mirrors what the DEX-Parser expects so the full pipeline works against these
PDFs out of the box — `make sample` exercises the real /v1/decisions/pdf
endpoint with these.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas


def _draw_pdf(out_path: Path, payload: dict) -> None:
    meta = payload["meta"]
    txns = payload["txns"]

    c = canvas.Canvas(str(out_path), pagesize=A4)
    width, height = A4
    y = height - 40
    c.setFont("Helvetica-Bold", 16)
    c.drawString(40, y, "Emirates NBD — Business Account Statement")
    y -= 24

    c.setFont("Helvetica", 10)
    fmt = lambda d: date.fromisoformat(d).strftime("%d/%m/%Y")
    header_lines = [
        f"Account Number: {meta['account_masked']}",
        f"Account Holder: {meta['holder']}                       Currency: AED",
        f"Statement Period: {fmt(meta['statement_from'])} to {fmt(meta['statement_to'])}",
        f"Opening Balance: {meta['opening_balance']:,.2f}",
        f"Closing Balance: {meta['closing_balance']:,.2f}",
    ]
    for line in header_lines:
        c.drawString(40, y, line)
        y -= 14

    y -= 10
    c.setStrokeColor(colors.black)
    c.line(40, y, width - 40, y); y -= 16

    # Column headers
    c.setFont("Helvetica-Bold", 10)
    c.drawString(40, y,  "Date")
    c.drawString(120, y, "Description")
    c.drawString(380, y, "Amount (AED)")
    c.drawString(480, y, "Balance (AED)")
    y -= 14
    c.line(40, y, width - 40, y); y -= 12

    c.setFont("Helvetica", 9)
    for t in txns:
        if y < 60:
            c.showPage()
            y = height - 40
            c.setFont("Helvetica", 9)
        d = date.fromisoformat(t["ts"]).strftime("%d/%m/%Y")
        c.drawString(40, y,  d)
        c.drawString(120, y, t["description"][:48])
        c.drawRightString(465, y, f"{t['amount_aed']:,.2f}")
        c.drawRightString(560, y, f"{t['balance_after_aed']:,.2f}")
        y -= 12

    y -= 12
    c.setFont("Helvetica-Oblique", 8)
    c.drawString(40, y, "End of statement — this is a synthetic test document.")
    c.save()


def main(
    src_dir: Path = Path("data/synthetic/sample_text"),
    out_dir: Path = Path("data/samples"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(src_dir.glob("*.txns.json"))
    if not files:
        raise SystemExit(
            f"No sample text statements in {src_dir}. "
            "Run `python scripts/generate_synthetic_statements.py` first."
        )
    for f in files:
        payload = json.loads(f.read_text())
        out_path = out_dir / (f.stem.replace(".txns", "") + ".pdf")
        _draw_pdf(out_path, payload)
        print(f"[pdf] {out_path}  ({out_path.stat().st_size // 1024} KB)")
    print("[pdf] ✅ done")


if __name__ == "__main__":
    main()
