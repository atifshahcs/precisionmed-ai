from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

DB_PATH = ROOT / "data/database/precisionmed.duckdb"

REPORT_DIR = ROOT / "reports/ml"
MODEL_DIR = ROOT / "artifacts/models"