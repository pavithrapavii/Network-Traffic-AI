import sqlite3
import json
from datetime import datetime
from pathlib import Path
from werkzeug.security import generate_password_hash, check_password_hash
from config import DB_PATH


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    conn = get_connection(db_path)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            created_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            rows INTEGER,
            columns INTEGER,
            label_column TEXT,
            class_distribution TEXT,
            uploaded_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS training_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_name TEXT,
            status TEXT NOT NULL,
            known_classes TEXT,
            held_out_classes TEXT,
            metrics_json TEXT,
            training_time_sec REAL,
            created_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id TEXT NOT NULL,
            row_index INTEGER,
            predicted_label TEXT NOT NULL,
            raw_mlp_label TEXT,
            confidence REAL,
            mahalanobis_distance REAL,
            threshold REAL,
            is_unknown INTEGER NOT NULL,
            evidence_json TEXT,
            explanation TEXT,
            created_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_name TEXT NOT NULL,
            report_type TEXT NOT NULL,
            file_path TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    # Seed default admin account if none exists
    existing = cur.execute("SELECT id FROM users WHERE username = ?", ("admin",)).fetchone()
    if not existing:
        cur.execute(
            "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
            ("admin", generate_password_hash("admin123"), "admin", datetime.now().isoformat())
        )

    conn.commit()
    conn.close()


def create_user(username: str, password: str, role: str = "analyst") -> tuple[bool, str]:
    username = username.strip()
    if not username or len(password) < 4:
        return False, "Username is required and password must be at least 4 characters."
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
            (username, generate_password_hash(password), role, datetime.now().isoformat())
        )
        conn.commit()
        return True, "Account created successfully."
    except sqlite3.IntegrityError:
        return False, "Username already exists."
    finally:
        conn.close()


def verify_user(username: str, password: str):
    conn = get_connection()
    row = conn.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
    conn.close()
    if row and check_password_hash(row["password_hash"], password):
        return {"id": row["id"], "username": row["username"], "role": row["role"]}
    return None


def log_dataset(filename: str, rows: int, columns: int, label_column: str, class_dist: dict):
    conn = get_connection()
    conn.execute(
        "INSERT INTO datasets (filename, rows, columns, label_column, class_distribution, uploaded_at) VALUES (?, ?, ?, ?, ?, ?)",
        (filename, rows, columns, label_column, json.dumps(class_dist), datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


def log_training_run(run_name: str, status: str, known_classes: list, held_out: list, metrics: dict, elapsed: float):
    conn = get_connection()
    conn.execute(
        "INSERT INTO training_runs (run_name, status, known_classes, held_out_classes, metrics_json, training_time_sec, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (run_name, status, json.dumps(known_classes), json.dumps(held_out), json.dumps(metrics), elapsed, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


def log_predictions(batch_id: str, records: list):
    conn = get_connection()
    now = datetime.now().isoformat()
    conn.executemany(
        """INSERT INTO predictions
        (batch_id, row_index, predicted_label, raw_mlp_label, confidence, mahalanobis_distance, threshold, is_unknown, evidence_json, explanation, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                batch_id,
                r.get("row_index", i),
                r["predicted_label"],
                r.get("raw_mlp_label", r["predicted_label"]),
                float(r["confidence"]),
                float(r["mahalanobis_distance"]),
                float(r["threshold"]),
                int(r["is_unknown"]),
                json.dumps(r.get("evidence", {})),
                r.get("explanation", ""),
                now,
            )
            for i, r in enumerate(records)
        ]
    )
    conn.commit()
    conn.close()


def log_report(report_name: str, report_type: str, file_path: str):
    conn = get_connection()
    conn.execute(
        "INSERT INTO reports (report_name, report_type, file_path, created_at) VALUES (?, ?, ?, ?)",
        (report_name, report_type, file_path, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


def get_recent_records(table: str, limit: int = 50):
    allowed = {"datasets", "training_runs", "predictions", "reports"}
    if table not in allowed:
        raise ValueError(f"Unsupported table: {table}")
    conn = get_connection()
    rows = conn.execute(f"SELECT * FROM {table} ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]