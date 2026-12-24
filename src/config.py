from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"

SAMPLE_CREDIT_PATH = DATA_DIR / "sample_credit_risk.csv"

TARGET_COL = "default_label"
ID_COL = "record_id"
DEFAULT_SEED = 42
MIN_SUBGROUP_DISPLAY = 10