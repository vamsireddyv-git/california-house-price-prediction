"""Settings for the whole project. Change things here, not in the code."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET = "MedHouseVal"
FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]

DATA_PATH = PROJECT_ROOT / "data" / "california_housing.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "final_report.md"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
