import joblib
import numpy as np
import torch
from typing import Dict, List, Tuple
from config import PROTOTYPES_PATH, THRESHOLDS_PATH


def fit_open_world_model(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_val: np.ndarray,
    y_val: np.ndarray,
    class_names: List[str],
    quantile: float = 0.95,
    cov_reg: float = 1e-3,
    save_artifacts: bool = True,
) -> Tuple[Dict, Dict]:
    """
    Computes class prototypes, regularized shared covariance inverse,
    and validation-calibrated Mahalanobis distance thresholds.
    """
    num_classes = len(class_names)
    dim = Z_train.shape[1]
    prototypes = np.zeros((num_classes, dim), dtype=np.float64)
    centered_list = []

    for c in range(num_classes):
        zc = Z_train[y_train == c]
        if len(zc) == 0:
            continue
        mu = zc.mean(axis=0)
        prototypes[c] = mu
        centered_list.append(zc - mu)

    centered = np.vstack(centered_list) if centered_list else np.zeros((1, dim))
    cov = np.cov(centered, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    cov_reg_mat = cov + np.eye(dim) * cov_reg
    inv_cov = np.linalg.pinv(cov_reg_mat)

    def min_mahalanobis(Z: np.ndarray) -> np.ndarray:
        dists = np.zeros((len(Z), num_classes), dtype=np.float64)
        for c in range(num_classes):
            diff = Z - prototypes[c]
            dists[:, c] = np.sqrt(np.maximum(np.sum((diff @ inv_cov) * diff, axis=1), 0.0))
        return dists.min(axis=1)

    val_dists = min_mahalanobis(Z_val) if len(Z_val) > 0 else min_mahalanobis(Z_train)
    global_threshold = float(np.quantile(val_dists, quantile))

    proto_data = {
        "prototypes": prototypes,
        "inv_cov": inv_cov,
        "class_names": class_names,
        "cov_reg": cov_reg,
    }
    thresh_data = {
        "global_threshold": global_threshold,
        "quantile": quantile,
    }

    if save_artifacts:
        joblib.dump(proto_data, PROTOTYPES_PATH)
        joblib.dump(thresh_data, THRESHOLDS_PATH)

    return proto_data, thresh_data


def predict_open_world(
    Z: np.ndarray,
    classifier: torch.nn.Module,
    proto_data: Dict,
    thresh_data: Dict,
) -> List[Dict]:
    prototypes = proto_data["prototypes"]
    inv_cov = proto_data["inv_cov"]
    class_names = proto_data["class_names"]
    threshold = float(thresh_data["global_threshold"])

    classifier.eval()
    with torch.no_grad():
        logits = classifier(torch.from_numpy(Z.astype(np.float32)))
        probs = torch.softmax(logits, dim=-1).numpy()

    results = []
    for i in range(len(Z)):
        z = Z[i]
        pred_idx = int(np.argmax(probs[i]))
        confidence = float(probs[i][pred_idx])
        raw_label = class_names[pred_idx]

        dists = []
        for c in range(len(class_names)):
            diff = z - prototypes[c]
            d = float(np.sqrt(max(float(diff @ inv_cov @ diff), 0.0)))
            dists.append(d)
        min_dist = min(dists)
        is_unknown = bool(min_dist > threshold)

        results.append({
            "row_index": i,
            "predicted_label": "UNKNOWN" if is_unknown else raw_label,
            "raw_mlp_label": raw_label,
            "confidence": round(confidence, 4),
            "mahalanobis_distance": round(min_dist, 4),
            "threshold": round(threshold, 4),
            "is_unknown": is_unknown,
        })
    return results
