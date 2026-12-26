import os
import time
import uuid
from functools import wraps

import joblib
import pandas as pd
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from flask_cors import CORS
from werkzeug.utils import secure_filename

from config import (
    ALLOWED_EXTENSIONS,
    CLASSIFIER_MODEL_PATH,
    DATASETS_DIR,
    DEFAULT_HYPERPARAMS,
    ENCODER_MODEL_PATH,
    MAX_UPLOAD_SIZE_MB,
    PROTOTYPES_PATH,
    REPORTS_DIR,
    THRESHOLDS_PATH,
)
from src.data_loader import detect_label_column, inspect_dataframe, load_csv
from src.database import (
    create_user,
    get_recent_records,
    init_db,
    log_dataset,
    log_predictions,
    log_report,
    log_training_run,
    verify_user,
)
from src.evaluation import evaluate_open_world
from src.genai_explainer import explain_prediction
from src.hybrid_model import extract_embeddings, load_hybrid_ssl, train_hybrid_ssl
from src.open_world import fit_open_world_model, predict_open_world
from src.preprocessing import preprocess_and_split, transform_for_inference
from src.report_generator import (
    generate_csv_report,
    generate_json_report,
    generate_pdf_report,
)
from src.train_classifier import load_mlp_classifier, train_mlp_classifier

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "netflow-ai-secure-session-2026")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE_MB * 1024 * 1024
CORS(app)
init_db()


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user" not in session:
            if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return jsonify({"error": "Authentication required. Please sign in."}), 401
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapper


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("dashboard"))
    error = None
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        user = verify_user(username, password)
        if user:
            session.clear()
            session["user"] = user
            return redirect(url_for("dashboard"))
        error = "Invalid username or password."
    return render_template("login.html", error=error)


@app.route("/register", methods=["POST"])
def register():
    username = request.form.get("username", "")
    password = request.form.get("password", "")
    ok, msg = create_user(username, password, role="analyst")
    if ok:
        flash("Account created! You can now sign in.", "success")
    else:
        flash(msg, "error")
    return redirect(url_for("login"))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    return render_template("index.html")


@app.route("/dashboard")
@login_required
def dashboard():
    datasets = get_recent_records("datasets", 10)
    runs = get_recent_records("training_runs", 10)
    preds = get_recent_records("predictions", 20)
    reports = get_recent_records("reports", 10)
    return render_template("dashboard.html", datasets=datasets, runs=runs, preds=preds, reports=reports)


@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    if request.method == "POST":
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400
        file = request.files["file"]
        if file.filename == "" or not allowed_file(file.filename):
            return jsonify({"error": "Invalid file type. Only CSV allowed."}), 400
        fname = secure_filename(file.filename)
        save_path = DATASETS_DIR / fname
        file.save(save_path)
        df = load_csv(save_path)
        info = inspect_dataframe(df)
        log_dataset(fname, info["rows"], info["columns"], info["label_column"], info["class_distribution"])
        return jsonify({"message": "Uploaded successfully", "filename": fname, "info": info})
    files = [f.name for f in sorted(DATASETS_DIR.glob("*.csv"))]
    return render_template("upload.html", files=files)


@app.route("/training", methods=["GET", "POST"])
@login_required
def training():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        filename = data.get("filename")
        if not filename:
            csvs = sorted(DATASETS_DIR.glob("*.csv"))
            if not csvs:
                return jsonify({"error": "No dataset CSV found in datasets/CIC-IDS2017/"}), 400
            file_path = csvs[0]
        else:
            file_path = DATASETS_DIR / secure_filename(filename)

        if not file_path.exists():
            return jsonify({"error": f"Dataset not found: {file_path.name}"}), 404

        t0 = time.time()
        held_out = data.get("held_out_classes", DEFAULT_HYPERPARAMS["held_out_classes"])
        epochs_ssl = int(data.get("epochs_ssl", DEFAULT_HYPERPARAMS["epochs_ssl"]))
        epochs_clf = int(data.get("epochs_clf", DEFAULT_HYPERPARAMS["epochs_clf"]))
        sample_rows = data.get("sample_rows")
        sample_rows = int(sample_rows) if sample_rows else None

        df = load_csv(file_path, sample_rows=sample_rows)
        label_col = detect_label_column(df)
        prep = preprocess_and_split(df, label_col=label_col, held_out_classes=held_out)

        ssl_model, ssl_hist = train_hybrid_ssl(prep["X_train"], epochs=epochs_ssl)
        Z_train = extract_embeddings(ssl_model, prep["X_train"])
        Z_val = extract_embeddings(ssl_model, prep["X_val"])
        Z_test_k = extract_embeddings(ssl_model, prep["X_test_known"])
        Z_test_u = extract_embeddings(ssl_model, prep["X_test_unknown"])

        class_names = prep["label_encoder"].classes_.tolist()
        clf, clf_hist = train_mlp_classifier(Z_train, prep["y_train"], Z_val, prep["y_val"], len(class_names), epochs=epochs_clf)
        proto_data, thresh_data = fit_open_world_model(Z_train, prep["y_train"], Z_val, prep["y_val"], class_names)

        preds_k = predict_open_world(Z_test_k, clf, proto_data, thresh_data)
        preds_u = predict_open_world(Z_test_u, clf, proto_data, thresh_data) if len(Z_test_u) else []
        y_k_str = prep["label_encoder"].inverse_transform(prep["y_test_known"]).tolist()
        metrics = evaluate_open_world(y_k_str, preds_k, prep["y_test_unknown_str"].tolist(), preds_u)

        elapsed = round(time.time() - t0, 2)
        log_training_run(file_path.name, "completed", class_names, held_out, metrics, elapsed)
        return jsonify({"status": "completed", "training_time_sec": elapsed, "metrics": metrics, "ssl_history": ssl_hist, "clf_history": clf_hist})

    csvs = [f.name for f in sorted(DATASETS_DIR.glob("*.csv"))]
    return render_template("training.html", files=csvs)


@app.route("/prediction", methods=["GET", "POST"])
@login_required
def prediction():
    if request.method == "POST":
        if not (ENCODER_MODEL_PATH.exists() and CLASSIFIER_MODEL_PATH.exists() and PROTOTYPES_PATH.exists()):
            return jsonify({"error": "Model artifacts missing. Train the model first."}), 400
        if "file" not in request.files:
            return jsonify({"error": "Upload a CSV file for prediction."}), 400

        file = request.files["file"]
        df = pd.read_csv(file, nrows=500, low_memory=False)
        X, _, _ = transform_for_inference(df)

        ssl_model = load_hybrid_ssl()
        clf = load_mlp_classifier()
        proto_data = joblib.load(PROTOTYPES_PATH)
        thresh_data = joblib.load(THRESHOLDS_PATH)

        Z = extract_embeddings(ssl_model, X)
        results = predict_open_world(Z, clf, proto_data, thresh_data)

        use_ollama = request.form.get("use_ollama", "false").lower() == "true"
        for r in results:
            exp = explain_prediction(r, use_ollama=use_ollama)
            r["explanation"] = exp["explanation"]
            r["explanation_source"] = exp["source"]

        batch_id = str(uuid.uuid4())[:8]
        log_predictions(batch_id, results)

        csv_p = generate_csv_report(results, prefix=f"pred_{batch_id}")
        json_p = generate_json_report(results, prefix=f"pred_{batch_id}")
        pdf_p = generate_pdf_report(results, prefix=f"pred_{batch_id}")
        log_report(csv_p.name, "CSV", str(csv_p))
        log_report(json_p.name, "JSON", str(json_p))
        log_report(pdf_p.name, "PDF", str(pdf_p))

        return jsonify({
            "batch_id": batch_id,
            "total": len(results),
            "unknown_count": sum(1 for r in results if r["is_unknown"]),
            "results": results,
            "downloads": {"csv": csv_p.name, "json": json_p.name, "pdf": pdf_p.name},
        })
    return render_template("prediction.html")


@app.route("/explanation")
@login_required
def explanation():
    preds = get_recent_records("predictions", 30)
    return render_template("explanation.html", preds=preds)


@app.route("/reports")
@login_required
def reports():
    all_reports = get_recent_records("reports", 50)
    return render_template("reports.html", reports=all_reports)


@app.route("/download/<filename>")
@login_required
def download_file(filename: str):
    path = REPORTS_DIR / secure_filename(filename)
    if not path.exists():
        return jsonify({"error": "File not found"}), 404
    return send_file(path, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)