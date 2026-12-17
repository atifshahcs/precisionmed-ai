from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

DB_PATH = ROOT / "data/database/precisionmed.duckdb"

REPORT_DIR = ROOT / "reports/ml"
MODEL_DIR = ROOT / "artifacts/models"

DATA_QUALITY_DIR = ROOT / "reports/data_quality"
ETL_REPORT_PATH = DATA_QUALITY_DIR / "etl_report.json"
PATIENT_SPLIT_PATH = MODEL_DIR / "patient_split.csv"
