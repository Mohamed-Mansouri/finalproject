"""Configuration for Clustering Task - Member 3."""

from pathlib import Path

# Task-specific settings
TASK_NAME = "Clustering"
TASK_SHORT = "clust"
MEMBER = "Member 3"

# Paths
TASK_DIR = Path(__file__).parent
MODELS_DIR = TASK_DIR / "models"
LOGS_DIR = TASK_DIR / "logs"

# Ensure directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameters for Clustering
CLUSTERING_PARAMS = {
    "kmeans": {
        "n_clusters": 4,
        "n_init": 10,
        "random_state": 42,
    },
    "dbscan": {
        "eps": 3.5,
        "min_samples": 5,
    },
    "pca": {
        "n_components": 2,
        "random_state": 42,
    }
}

# ML settings
RANDOM_STATE = 42

# Data settings
SAMPLE_RATINGS = 5000

# Feature settings
N_FEATURE_DIMS = 23  # user stats + 20 genre preferences

# Genre list
ALL_GENRES = [
    "(no genres listed)", "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
]
