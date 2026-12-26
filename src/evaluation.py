import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from config import OUTPUTS_DIR


def evaluate_open_world(
    y_true_known_str: List[str],
    preds_known: List[Dict],
    y_true_unknown_str: List[str],
    preds_unknown: List[Dict],
) -> Dict:
    y_pred_known_raw = [p["raw_mlp_label"] for p in preds_known]
    y_pred_known_ow = [p["predicted_label"] for p in preds_known]

    acc = accuracy_score(y_true_known_str, y_pred_known_raw) if len(y_true_known_str) else 0.0
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true_known_str, y_pred_known_raw, average="weighted", zero_division=0
    ) if len(y_true_known_str) else (0.0, 0.0, 0.0, None)

    frr = float(np.mean([1.0 if p["is_unknown"] else 0.0 for p in preds_known])) if preds_known else 0.0
    far = float(np.mean([0.0 if p["is_unknown"] else 1.0 for p in preds_unknown])) if preds_unknown else 0.0

    # Unknown detection precision & recall
    tp_unk = sum(1 for p in preds_unknown if p["is_unknown"])
    fp_unk = sum(1 for p in preds_known if p["is_unknown"])
    fn_unk = sum(1 for p in preds_unknown if not p["is_unknown"])
    unk_prec = tp_unk / (tp_unk + fp_unk) if (tp_unk + fp_unk) > 0 else 0.0
    unk_rec = tp_unk / (tp_unk + fn_unk) if (tp_unk + fn_unk) > 0 else 0.0

    # Save confusion matrix figure
    cm_path = OUTPUTS_DIR / "confusion_matrix.png"
    if len(y_true_known_str) > 0:
        labels = sorted(list(set(y_true_known_str) | set(y_pred_known_raw)))
        cm = confusion_matrix(y_true_known_str, y_pred_known_raw, labels=labels)
        fig, ax = plt.subplots(figsize=(7, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Known-Class Confusion Matrix")
        fig.colorbar(im, ax=ax)
        plt.tight_layout()
        fig.savefig(cm_path, dpi=120)
        plt.close(fig)

    return {
        "known_accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "unknown_precision": round(float(unk_prec), 4),
        "unknown_recall": round(float(unk_rec), 4),
        "false_rejection_rate": round(float(frr), 4),
        "false_acceptance_rate": round(float(far), 4),
        "known_samples_tested": len(preds_known),
        "unknown_samples_tested": len(preds_unknown),
        "confusion_matrix_image": str(cm_path.name) if cm_path.exists() else None,
    }
