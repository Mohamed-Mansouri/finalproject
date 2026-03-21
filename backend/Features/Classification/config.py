"""Configuration for Classification Task - Member 1."""

from pathlib import Path

# Task-specific settings
TASK_NAME = "Classification"
TASK_SHORT = "clf"
MEMBER = "Member 1"

# Paths
TASK_DIR = Path(__file__).parent
MODELS_DIR = TASK_DIR / "models"
LOGS_DIR = TASK_DIR / "logs"

# Ensure directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameters for Classification
CLASSIFICATION_PARAMS = {
    "knn": {
        "n_neighbors": 20,
        "weights": "distance",
        "cv": 5,
    },
    "svm": {
        "C": [0.1, 1, 10],
        "kernel": ["linear", "rbf"],
        "cv": 5,
    },
    "xgboost": {
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
        "n_estimators": [100, 200, 300],
        "cv": 3,
        "eval_metric": "mlogloss",
    }
}

# ML settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
TRAIN_SIZE = 0.8

# Data settings
SAMPLE_RATINGS = 300000

# Genre list
ALL_GENRES = [
    "(no genres listed)", "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
]

# Feature settings
N_FEATURE_DIMS = 46  # avg and prop for 20 genres + basic stats
