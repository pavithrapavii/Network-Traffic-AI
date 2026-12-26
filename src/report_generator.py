import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from config import REPORTS_DIR


def generate_csv_report(records: List[Dict], prefix: str = "predictions") -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = REPORTS_DIR / f"{prefix}_{ts}.csv"
    if not records:
        out_path.write_text("", encoding="utf-8")
        return out_path
    keys = list(records[0].keys())
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    return out_path


def generate_json_report(records: List[Dict], metrics: Dict = None, prefix: str = "report") -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = REPORTS_DIR / f"{prefix}_{ts}.json"
    payload = {
        "generated_at": datetime.now().isoformat(),
        "metrics": metrics or {},
        "total_predictions": len(records),
        "predictions": records,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path


def generate_pdf_report(records: List[Dict], metrics: Dict = None, prefix: str = "analysis_report") -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = REPORTS_DIR / f"{prefix}_{ts}.pdf"
    c = canvas.Canvas(str(out_path), pagesize=letter)
    width, height = letter

    y = height - 50
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, y, "Privacy-Aware Open-World Network Traffic Analysis Report")
    y -= 20
    c.setFont("Helvetica", 9)
    c.drawString(40, y, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    y -= 25

    if metrics:
        c.setFont("Helvetica-Bold", 11)
        c.drawString(40, y, "Evaluation Metrics")
        y -= 16
        c.setFont("Helvetica", 9)
        for k, v in metrics.items():
            if k == "confusion_matrix_image":
                continue
            c.drawString(50, y, f"{k}: {v}")
            y -= 13
        y -= 10

    c.setFont("Helvetica-Bold", 11)
    c.drawString(40, y, f"Prediction Summary (Showing up to 25 of {len(records)} records)")
    y -= 16
    c.setFont("Helvetica", 8)
    for rec in records[:25]:
        if y < 60:
            c.showPage()
            y = height - 50
            c.setFont("Helvetica", 8)
        line = (
            f"Row {rec.get('row_index')}: {rec.get('predicted_label')} | "
            f"Conf: {rec.get('confidence')} | Dist: {rec.get('mahalanobis_distance')} | "
            f"Thr: {rec.get('threshold')}"
        )
        c.drawString(50, y, line)
        y -= 12

    c.save()
    return out_path
