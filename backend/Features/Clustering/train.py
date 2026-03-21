"""Clustering - Train & Save Models (Aligned with ML.ipynb)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import joblib

from core.data_loader import DataLoader
from Features.Clustering.config import (
    ALL_GENRES, MODELS_DIR, RANDOM_STATE, SAMPLE_RATINGS,
    CLUSTERING_PARAMS, DBSCANPredictor
)


def load_and_prepare_data():
    """Load and prepare data for clustering."""
    print("Loading data...")
    loader = DataLoader()
    df_ratings = loader.load_ratings_sample(nrows=SAMPLE_RATINGS)
    df_movies = loader.movies

    # Merge with genres
    df = df_ratings.merge(df_movies[['movieId', 'genres']], on='movieId')
    df['genres_list'] = df['genres'].apply(lambda x: x.split('|') if isinstance(x, str) else [])

    return df

def create_features(df):
    """Create features for clustering (matching ML.ipynb)."""
    print("Creating features...")
    features = []
    user_ids = []

    # For each user
    for user_id in df['userId'].unique():
        user_ratings = df[df['userId'] == user_id]

        # Feature 1-20: Average rating for each genre
        feature_vector = []
        for genre in ALL_GENRES:
            genre_mask = user_ratings['genres_list'].apply(lambda g: genre in g)
            genre_ratings = user_ratings[genre_mask]['rating']
            avg = genre_ratings.mean() if len(genre_ratings) > 0 else 0.0
            feature_vector.append(avg)

        # Feature 21: User average rating
        user_avg = user_ratings['rating'].mean()
        feature_vector.append(user_avg)

        # Feature 22: User count of ratings
        user_count = len(user_ratings)
        feature_vector.append(user_count)

        features.append(feature_vector)
        user_ids.append(user_id)

    X = np.array(features)
    print(f"Features shape: {X.shape}")

    return X, user_ids

def train_and_save_models(X, user_ids):
    """Train K-Means and DBSCAN, and generate PCA visualization."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 1. K-Means
    print("\n[1/3] Training K-Means...")
    kmeans_model = KMeans(
        n_clusters=CLUSTERING_PARAMS['kmeans']['n_clusters'],
        n_init=CLUSTERING_PARAMS['kmeans']['n_init'],
        random_state=CLUSTERING_PARAMS['kmeans']['random_state']
    )
    kmeans_clusters = kmeans_model.fit_predict(X_scaled)

    # Save K-Means model
    kmeans_path = MODELS_DIR / 'kmeans_best.pkl'
    joblib.dump({'model': kmeans_model, 'scaler': scaler}, kmeans_path)

    # Get cluster distribution
    unique_km, counts_km = np.unique(kmeans_clusters, return_counts=True)
    km_dist = dict(zip(unique_km, counts_km))
    print(f"[OK] K-Means - Cluster distribution: {km_dist}")
    results['kmeans'] = km_dist

    # 2. DBSCAN
    print("\n[2/3] Training DBSCAN...")
    dbscan_model = DBSCAN(
        eps=CLUSTERING_PARAMS['dbscan']['eps'],
        min_samples=CLUSTERING_PARAMS['dbscan']['min_samples']
    )
    dbscan_clusters = dbscan_model.fit_predict(X_scaled)

    # Wrap DBSCAN for prediction capability
    dbscan_predictor = DBSCANPredictor(dbscan_model, X_scaled, dbscan_clusters)

    # Save DBSCAN model with predictor wrapper
    dbscan_path = MODELS_DIR / 'dbscan_best.pkl'
    joblib.dump({'model': dbscan_predictor, 'scaler': scaler}, dbscan_path)

    # Get cluster distribution
    unique_db, counts_db = np.unique(dbscan_clusters, return_counts=True)
    db_dist = dict(zip(unique_db, counts_db))
    n_clusters_db = len(set(dbscan_clusters)) - (1 if -1 in dbscan_clusters else 0)
    n_noise_db = list(dbscan_clusters).count(-1)
    print(f"[OK] DBSCAN - Clusters: {n_clusters_db}, Noise points: {n_noise_db}, Distribution: {db_dist}")
    results['dbscan'] = db_dist

    # 3. PCA for visualization
    print("\n[3/3] Computing PCA for visualization...")
    pca_model = PCA(n_components=CLUSTERING_PARAMS['pca']['n_components'])
    X_pca = pca_model.fit_transform(X_scaled)

    # Save PCA model
    pca_path = MODELS_DIR / 'pca_visualization.pkl'
    joblib.dump({'model': pca_model, 'scaler': scaler, 'X_pca': X_pca}, pca_path)
    print(f"[OK] PCA - Explained variance ratio: {pca_model.explained_variance_ratio_}")

    return results

def main():
    """Main pipeline."""
    print("\n" + "="*60)
    print("CLUSTERING: Group Similar Users")
    print("="*60)

    # Load data
    df = load_and_prepare_data()

    # Create features
    X, user_ids = create_features(df)

    # Train and save
    results = train_and_save_models(X, user_ids)

    # Summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"K-Means distribution: {results['kmeans']}")
    print(f"DBSCAN distribution: {results['dbscan']}")

    print("\n[OK] Clustering training complete!")

if __name__ == "__main__":
    main()
