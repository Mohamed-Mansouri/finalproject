"""Clustering Models - Member 3.

User segmentation by genre preferences using K-Means and DBSCAN.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import joblib
from pathlib import Path
from .config import CLUSTERING_PARAMS, MODELS_DIR, RANDOM_STATE

class ClusteringModels:
    """Clustering models for user segmentation."""

    def __init__(self):
        self.models = {}
        self.results = {}
        self.pca = None
        self.labels = {}

    def train_kmeans(self, X):
        """Train K-Means clustering."""
        print("\n[K-Means] Training KMeans Clustering...")

        n_clusters_list = [3, 4, 5, 6, 7]
        best_n_clusters = None
        best_score = float('-inf')
        best_model = None

        for n_clusters in n_clusters_list:
            kmeans = KMeans(
                n_clusters=n_clusters,
                n_init=10,
                random_state=RANDOM_STATE,
                verbose=0
            )
            labels = kmeans.fit_predict(X)
            score = silhouette_score(X, labels)

            print(f"  n_clusters={n_clusters}: Silhouette={score:.4f}")

            if score > best_score:
                best_score = score
                best_n_clusters = n_clusters
                best_model = kmeans

        labels = best_model.predict(X)

        self.models['kmeans'] = best_model
        self.labels['kmeans'] = labels

        self.results['kmeans'] = {
            'n_clusters': best_n_clusters,
            'silhouette': silhouette_score(X, labels),
            'davies_bouldin': davies_bouldin_score(X, labels),
            'calinski_harabasz': calinski_harabasz_score(X, labels),
            'inertia': best_model.inertia_,
        }

        print(f"  Best n_clusters: {best_n_clusters}")
        print(f"  Silhouette Score: {self.results['kmeans']['silhouette']:.4f}")
        print(f"  Davies-Bouldin Index: {self.results['kmeans']['davies_bouldin']:.4f}")
        return self.results['kmeans']

    def train_dbscan(self, X):
        """Train DBSCAN clustering."""
        print("\n[DBSCAN] Training DBSCAN Clustering...")

        eps_list = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
        min_samples_list = [3, 5, 10]

        best_score = float('-inf')
        best_model = None
        best_params = None

        for eps in eps_list:
            for min_samples in min_samples_list:
                dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                labels = dbscan.fit_predict(X)

                # Skip if too many noise points or too few clusters
                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                n_noise = list(labels).count(-1)

                if n_clusters < 2 or n_noise > len(labels) * 0.5:
                    continue

                try:
                    score = silhouette_score(X, labels)
                    if score > best_score:
                        best_score = score
                        best_model = dbscan
                        best_params = {'eps': eps, 'min_samples': min_samples}
                except:
                    continue

        if best_model is None:
            print("  Warning: No valid DBSCAN configuration found, using default")
            best_model = DBSCAN(eps=2.5, min_samples=5)
            labels = best_model.fit_predict(X)
            best_params = {'eps': 2.5, 'min_samples': 5}

        labels = best_model.fit_predict(X)

        self.models['dbscan'] = best_model
        self.labels['dbscan'] = labels

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)

        self.results['dbscan'] = {
            'eps': best_params['eps'],
            'min_samples': best_params['min_samples'],
            'n_clusters': n_clusters,
            'n_noise_points': n_noise,
        }

        if best_score != float('-inf'):
            self.results['dbscan']['silhouette'] = best_score

        print(f"  Best params: eps={best_params['eps']}, min_samples={best_params['min_samples']}")
        print(f"  Clusters: {n_clusters}, Noise points: {n_noise}")
        return self.results['dbscan']

    def fit_pca(self, X):
        """Fit PCA for visualization."""
        print("\n[PCA] Fitting PCA for visualization...")

        self.pca = PCA(n_components=2, random_state=RANDOM_STATE)
        X_pca = self.pca.fit_transform(X)

        explained_var = self.pca.explained_variance_ratio_.sum()
        print(f"  Explained variance: {explained_var:.4f}")

        return X_pca

    def train_all(self, X):
        """Train all clustering models."""
        print("\n" + "="*60)
        print("CLUSTERING: Training all models...")
        print("="*60)

        self.train_kmeans(X)
        self.train_dbscan(X)
        self.fit_pca(X)

        self.print_summary()
        return self.results

    def print_summary(self):
        """Print summary of all model results."""
        print("\n" + "-"*60)
        print("CLUSTERING RESULTS SUMMARY")
        print("-"*60)

        for model_name, metrics in self.results.items():
            print(f"\n{model_name.upper()}:")
            for key, value in metrics.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.4f}")
                else:
                    print(f"  {key}: {value}")

    def save_best_model(self, model_name):
        """Save best model to disk."""
        if model_name in self.models:
            path = MODELS_DIR / f"{model_name}_best.pkl"
            joblib.dump(self.models[model_name], path)
            print(f"✓ Saved {model_name} to {path}")

    def save_all_models(self):
        """Save all models."""
        for model_name in self.models:
            self.save_best_model(model_name)

        # Save PCA
        if self.pca is not None:
            path = MODELS_DIR / "pca.pkl"
            joblib.dump(self.pca, path)
            print(f"✓ Saved PCA to {path}")

    def load_model(self, model_name):
        """Load a saved model."""
        path = MODELS_DIR / f"{model_name}_best.pkl"
        if path.exists():
            return joblib.load(path)
        raise FileNotFoundError(f"Model not found: {path}")

    def predict(self, model_name, X):
        """Make predictions with a specific model."""
        model = self.load_model(model_name)
        return model.predict(X)

    def get_labels(self, model_name):
        """Get cluster labels for a model."""
        if model_name in self.labels:
            return self.labels[model_name]
        return None
