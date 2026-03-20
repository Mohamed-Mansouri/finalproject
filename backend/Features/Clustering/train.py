"""Training script for Clustering Task - Member 3."""

import sys
from pathlib import Path

# Add parent directories to path for shared utilities
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from core.data_loader import DataLoader
from Features.Clustering.models import ClusteringModels
from Features.Clustering.config import RANDOM_STATE, SAMPLE_RATINGS, ALL_GENRES


def prepare_data(df_ratings, df_movies):
    """Prepare features for clustering."""
    print("\n[DATA PREP] Preparing clustering data...")

    # Sample data
    if len(df_ratings) > SAMPLE_RATINGS:
        df_ratings = df_ratings.sample(n=SAMPLE_RATINGS, random_state=RANDOM_STATE)

    # Merge ratings with movie info
    df = df_ratings.merge(df_movies[['movieId', 'genres']], on='movieId')

    # Parse genres
    df['genres_list'] = df['genres'].apply(lambda x: x.split('|') if isinstance(x, str) else [])

    # User-genre preference matrix
    users = df['userId'].unique()
    features_list = []

    for genre in ALL_GENRES:
        # Average rating by user for this genre
        user_genre_avg = df.groupby('userId').apply(
            lambda x: x[x['genres_list'].apply(lambda g: genre in g)]['rating'].mean(),
            include_groups=False
        )
        features_list.append(user_genre_avg.rename(genre))

    # Add user statistics
    user_avg_rating = df.groupby('userId')['rating'].mean()
    user_rating_count = df.groupby('userId')['rating'].count()

    features_list.append(user_avg_rating.rename('user_avg_rating'))
    features_list.append(user_rating_count.rename('user_rating_count'))

    X = pd.concat(features_list, axis=1).fillna(0)

    print(f"  Features shape: {X.shape}")
    print(f"  Genres included: {len(ALL_GENRES)}")

    return X


def main():
    """Main training pipeline."""
    print("\n" + "="*60)
    print("CLUSTERING TASK - Member 3")
    print("="*60)

    # Load data
    loader = DataLoader()
    df_ratings = loader.ratings
    df_movies = loader.movies

    # Prepare data
    X = prepare_data(df_ratings, df_movies)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"\nScaled features shape: {X_scaled.shape}")

    # Train models
    clust_models = ClusteringModels()
    results = clust_models.train_all(X_scaled)

    # Save best models
    clust_models.save_all_models()

    # Save scaler
    from pathlib import Path
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(exist_ok=True)
    import joblib
    joblib.dump(scaler, models_dir / "scaler.pkl")
    print(f"✓ Saved scaler to {models_dir / 'scaler.pkl'}")

    print("\n" + "="*60)
    print("✓ Clustering training complete!")
    print("="*60)


if __name__ == "__main__":
    main()
