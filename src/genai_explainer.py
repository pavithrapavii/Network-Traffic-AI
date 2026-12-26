import json
import requests
from typing import Dict
from config import OLLAMA_BASE_URL, OLLAMA_MODEL


def build_evidence_prompt(record: Dict) -> str:
    return (
        "You are a network traffic analysis assistant. Explain ONLY the verified model evidence below "
        "in 2-3 clear sentences. Do NOT invent network events, do NOT claim UNKNOWN is definitely malicious, "
        "and do NOT change the classifier's prediction.\n\n"
        f"Prediction Evidence:\n{json.dumps(record, indent=2)}"
    )


def fallback_explanation(record: Dict) -> str:
    label = record.get("predicted_label", "UNKNOWN")
    raw_label = record.get("raw_mlp_label", label)
    conf = record.get("confidence", 0.0)
    dist = record.get("mahalanobis_distance", 0.0)
    thr = record.get("threshold", 0.0)

    if record.get("is_unknown"):
        return (
            f"The flow was flagged as UNKNOWN because its Mahalanobis distance ({dist:.4f}) exceeded "
            f"the calibrated acceptance threshold ({thr:.4f}). Although the closed-set MLP assigned "
            f"'{raw_label}' with {conf*100:.1f}% confidence, there is insufficient evidence to confirm "
            f"a known category. Note: UNKNOWN does not automatically indicate malicious activity."
        )
    return (
        f"The flow was classified as '{label}' with {conf*100:.1f}% MLP confidence. "
        f"Its Mahalanobis distance ({dist:.4f}) fell within the calibrated acceptance threshold ({thr:.4f}), "
        f"supporting consistency with the known '{label}' traffic prototype."
    )


def explain_prediction(record: Dict, use_ollama: bool = True) -> Dict:
    prompt = build_evidence_prompt(record)
    if use_ollama:
        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
                timeout=8,
            )
            if resp.status_code == 200:
                text = resp.json().get("response", "").strip()
                if text:
                    return {"explanation": text, "source": f"ollama:{OLLAMA_MODEL}"}
        except Exception:
            pass
    return {"explanation": fallback_explanation(record), "source": "template_fallback"}
