"""Configuration for Recommendation Task - Member 4."""

from pathlib import Path

# Task-specific settings
TASK_NAME = "Recommendation"
TASK_SHORT = "reco"
MEMBER = "Member 4"

# Paths
TASK_DIR = Path(__file__).parent
MODELS_DIR = TASK_DIR / "models"
LOGS_DIR = TASK_DIR / "logs"

# Ensure directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameters for Recommendation
RECOMMENDATION_PARAMS = {
    "knn": {
        "n_neighbors": 6,
        "metric": "cosine",
        "algorithm": "brute",
    },
    "hybrid": {
        "collaborative_ratio": 0.45,
        "content_ratio": 0.55,
    }
}

# ML settings
RANDOM_STATE = 42

# Data settings
SAMPLE_RATINGS = 5000

# Feature settings
N_FEATURE_DIMS = 3472  # 45% collaborative + 55% content
COLLABORATIVE_RATIO = 0.45
CONTENT_RATIO = 0.55

# Genre list
ALL_GENRES = [
    "(no genres listed)", "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
]
