import numpy as np
import pandas as pd
from src.preprocessing import preprocess_and_split
from src.hybrid_model import train_hybrid_ssl, extract_embeddings
from src.train_classifier import train_mlp_classifier
from src.open_world import fit_open_world_model, predict_open_world


def test_end_to_end_cpu_pipeline():
    rng = np.random.default_rng(42)
    n = 120
    df = pd.DataFrame({
        "Flow Duration": rng.normal(100, 10, n),
        "Total Fwd Packets": rng.normal(5, 1, n),
        "Total Backward Packets": rng.normal(4, 1, n),
        "Packet Length Mean": rng.normal(500, 50, n),
        "Label": (["BENIGN"] * 50) + (["DoS"] * 50) + (["Bot"] * 20),
    })

    prep = preprocess_and_split(df, label_col="Label", held_out_classes=["Bot"], save_artifacts=False)
    assert prep["X_train"].shape[1] == 4
    assert len(prep["X_test_unknown"]) == 20

    ssl_model, _ = train_hybrid_ssl(prep["X_train"], epochs=2, batch_size=32, save_embeddings_csv=False)
    Z_train = extract_embeddings(ssl_model, prep["X_train"])
    Z_val = extract_embeddings(ssl_model, prep["X_val"])
    Z_test_k = extract_embeddings(ssl_model, prep["X_test_known"])

    classes = prep["label_encoder"].classes_.tolist()
    clf, _ = train_mlp_classifier(Z_train, prep["y_train"], Z_val, prep["y_val"], len(classes), epochs=2, batch_size=32)
    proto, thr = fit_open_world_model(Z_train, prep["y_train"], Z_val, prep["y_val"], classes, save_artifacts=False)
    preds = predict_open_world(Z_test_k, clf, proto, thr)
    assert len(preds) == len(Z_test_k)
    assert "mahalanobis_distance" in preds[0]
