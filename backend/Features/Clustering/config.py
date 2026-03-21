"""Configuration for Clustering Task - Member 3."""

from pathlib import Path
import numpy as np
from sklearn.neighbors import NearestNeighbors


class DBSCANPredictor:
    """Wrapper for DBSCAN to enable prediction on new data points."""

    def __init__(self, dbscan_model, X_train, labels_train):
        """Initialize wrapper with fitted DBSCAN and training data."""
        self.dbscan = dbscan_model
        self.X_train = X_train
        self.labels_train = labels_train

        # Build KNN index on core points to find nearest cluster
        core_mask = labels_train != -1
        if core_mask.sum() > 0:
            self.knn = NearestNeighbors(n_neighbors=5, metric='euclidean')
            self.knn.fit(X_train[core_mask])
            self.core_labels = labels_train[core_mask]
        else:
            self.knn = None

    def predict(self, X):
        """Predict cluster for new data points using nearest neighbor in training set."""
        if self.knn is None:
            # No core points, assign all to noise
            return np.full(len(X), -1)

        distances, indices = self.knn.kneighbors(X, n_neighbors=1)
        predictions = self.core_labels[indices.flatten()]
        return predictions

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
