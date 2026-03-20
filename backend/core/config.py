"""Shared configuration for all tasks."""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Create directories if they don't exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Machine learning settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
TRAIN_SIZE = 0.8
CV_FOLDS = 5

# Data settings
SAMPLE_RATINGS = 500000  # Default sample size
SAMPLE_GENOME = 500000

# Model directories (one per member)
CLF_MODELS_DIR = MODELS_DIR / "clf"
REG_MODELS_DIR = MODELS_DIR / "reg"
CLUST_MODELS_DIR = MODELS_DIR / "clust"
RECO_MODELS_DIR = MODELS_DIR / "reco"

for d in [CLF_MODELS_DIR, REG_MODELS_DIR, CLUST_MODELS_DIR, RECO_MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# CSV file names
RATINGS_FILE = DATA_DIR / "ratings.csv"
MOVIES_FILE = DATA_DIR / "movies.csv"
TAGS_FILE = DATA_DIR / "tags.csv"
GENOME_SCORES_FILE = DATA_DIR / "genome-scores.csv"
GENOME_TAGS_FILE = DATA_DIR / "genome-tags.csv"

# Logging
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Feature settings
ALL_GENRES = [
    "(no genres listed)", "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
]

# Hyperparameter defaults (can be overridden by each member)
CLASSIFICATION_PARAMS = {
    "knn": {"n_neighbors": 20, "weights": "distance"},
    "svm": {"C": 1, "kernel": "linear"},
    "xgboost": {"max_depth": 5, "learning_rate": 0.1, "n_estimators": 100}
}

REGRESSION_PARAMS = {
    "ridge": {"alpha": 5},
    "polynomial": {"degree": 2, "alpha": 10},
    "random_forest": {"n_estimators": 200, "max_depth": 15}
}

CLUSTERING_PARAMS = {
    "kmeans": {"n_clusters": 4, "random_state": RANDOM_STATE},
    "dbscan": {"eps": 3.5, "min_samples": 5}
}

RECOMMENDATION_PARAMS = {
    "knn": {"n_neighbors": 6, "metric": "cosine"}
}
