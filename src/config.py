from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "pbc2.csv"
RESULTS_DIR = ROOT / "results"

SEED = 42
LANDMARK_YEARS = 1.0
TEST_SIZE = 0.20
VAL_SIZE = 0.20

HIDDEN_SIZE = 32
DROPOUT = 0.20
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.001
EPOCHS = 300
PATIENCE = 30

NUMERIC_FEATURES = [
    "age", "serBilir", "serChol", "albumin",
    "alkaline", "SGOT", "platelets", "prothrombin",
]
CATEGORICAL_FEATURES = [
    "sex", "drug", "ascites", "hepatomegaly",
    "spiders", "edema",
]
