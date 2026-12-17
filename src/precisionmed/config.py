from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"

DB_PATH = DATA_DIR / "database/precisionmed.duckdb"

PROCESSED_DIR = DATA_DIR / "processed"

EXPRESSION_PATH = (
    PROCESSED_DIR / "expression_matrix.parquet"
)

EXPLORATORY_DIR = PROCESSED_DIR / "exploratory"

MODEL_DIR = PROJECT_ROOT / "artifacts/models"

SPLIT_PATH = MODEL_DIR / "patient_split.csv"

ML_REPORT_DIR = PROJECT_ROOT / "reports/ml"

MOLECULAR_REPORT_DIR = (
    PROJECT_ROOT / "reports/molecular_analysis"
)

MOLECULAR_TABLE_DIR = (
    MOLECULAR_REPORT_DIR / "tables"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_FOLDS = 5

MODEL_FILES = {
    "logistic_regression": (
        MODEL_DIR / "logistic_regression.joblib"
    ),
    "xgboost": MODEL_DIR / "xgboost.joblib",
}