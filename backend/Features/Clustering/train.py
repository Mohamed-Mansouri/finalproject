"""Clustering - Train & Save Model (Simplified)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import joblib

from core.data_loader import DataLoader
from Features.Clustering.config import ALL_GENRES, MODELS_DIR, RANDOM_STATE, SAMPLE_RATINGS


def load_and_prepare_data():
    """Load and prepare data for clustering."""
    print("Loading data...")
    loader = DataLoader()
    df_ratings = loader.ratings
    df_movies = loader.movies

    # Sample data
    print(f"Sampling {SAMPLE_RATINGS} ratings...")
    df_ratings = df_ratings.sample(n=SAMPLE_RATINGS, random_state=RANDOM_STATE)

    # Merge with genres
    df = df_ratings.merge(df_movies[['movieId', 'genres']], on='movieId')
    df['genres_list'] = df['genres'].apply(lambda x: x.split('|') if isinstance(x, str) else [])

    return df

def create_features(df):
    """Create features for clustering."""
    print("Creating features...")
    features = []

    # For each user
    for user_id in df['userId'].unique():
        user_ratings = df[df['userId'] == user_id]

        # Feature: Average rating for each genre
        feature_vector = []
        for genre in ALL_GENRES:
            genre_ratings = user_ratings[user_ratings['genres_list'].apply(lambda g: genre in g)]['rating']
            avg = genre_ratings.mean() if len(genre_ratings) > 0 else 0.0
            feature_vector.append(avg)

        # Add user statistics
        user_avg = user_ratings['rating'].mean()
        user_count = len(user_ratings)
        feature_vector.extend([user_avg, user_count])

        features.append(feature_vector)

    X = np.array(features)
    print(f"Features shape: {X.shape}")

    return X

def train_and_save_model(X):
    """Train K-Means and save model."""
    print("Training K-Means (k=5)...")

    model = KMeans(
        n_clusters=5,
        init='k-means++',
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    model.fit(X)

    # Save model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / 'kmeans_best.pkl'
    joblib.dump(model, model_path)
    print(f"✓ Model saved: {model_path}")

    # Get cluster distribution
    clusters = model.predict(X)
    unique, counts = np.unique(clusters, return_counts=True)
    print(f"✓ Cluster distribution: {dict(zip(unique, counts))}")

    return model

def main():
    """Main pipeline."""
    print("\n" + "="*60)
    print("CLUSTERING: Group Similar Users")
    print("="*60)

    # Load data
    df = load_and_prepare_data()

    # Create features
    X = create_features(df)

    # Train and save
    model = train_and_save_model(X)

    print("\n✓ Clustering training complete!")

if __name__ == "__main__":
    main()
