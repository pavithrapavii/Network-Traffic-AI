import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets" / "CIC-IDS2017"
MODELS_DIR = BASE_DIR / "models"
DATABASE_DIR = BASE_DIR / "database"
REPORTS_DIR = BASE_DIR / "reports"
OUTPUTS_DIR = BASE_DIR / "outputs"

for d in [DATASETS_DIR, MODELS_DIR, DATABASE_DIR, REPORTS_DIR, OUTPUTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DB_PATH = DATABASE_DIR / "project.db"
NORMALIZED_FEATURES_CSV = OUTPUTS_DIR / "Normalized_Feature.csv"
TRAFFIC_EMBEDDING_CSV = OUTPUTS_DIR / "Traffic_Embedding.csv"

ENCODER_MODEL_PATH = MODELS_DIR / "Encoded_Model.pth"
CLASSIFIER_MODEL_PATH = MODELS_DIR / "classifier.pth"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
FEATURE_CONFIG_PATH = MODELS_DIR / "feature_config.json"
PROTOTYPES_PATH = MODELS_DIR / "prototypes.pkl"
THRESHOLDS_PATH = MODELS_DIR / "thresholds.pkl"

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")

MAX_UPLOAD_SIZE_MB = 250
ALLOWED_EXTENSIONS = {"csv"}
RANDOM_SEED = 42

DEFAULT_HYPERPARAMS = {
    "dae_latent_dim": 32,
    "simclr_latent_dim": 32,
    "simclr_proj_dim": 16,
    "temperature": 0.5,
    "noise_factor": 0.15,
    "epochs_ssl": 10,
    "epochs_clf": 15,
    "batch_size": 256,
    "learning_rate": 1e-3,
    "held_out_classes": [],
    "mahalanobis_quantile": 0.95,
    "cov_regularization": 1e-3,
}
