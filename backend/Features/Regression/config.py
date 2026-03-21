"""Configuration for Regression Task - Member 2."""

from pathlib import Path

# Task-specific settings
TASK_NAME = "Regression"
TASK_SHORT = "reg"
MEMBER = "Member 2"

# Paths
TASK_DIR = Path(__file__).parent
MODELS_DIR = TASK_DIR / "models"
LOGS_DIR = TASK_DIR / "logs"

# Ensure directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameters for Regression
REGRESSION_PARAMS = {
    "ridge": {
        "alpha": 5,
    },
    "polynomial": {
        "degree": 2,
        "alpha": 10,
    },
    "random_forest": {
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
    }
}

# ML settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
TRAIN_SIZE = 0.8

# Data settings
SAMPLE_RATINGS = 50000

# Feature settings
N_FEATURE_DIMS = 48  # user/movie stats, biases, temporal, genres

# Genre list
ALL_GENRES = [
    "(no genres listed)", "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
]
