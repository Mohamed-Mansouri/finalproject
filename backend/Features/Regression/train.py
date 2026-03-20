"""Training script for Regression Task - Member 2."""

import sys
from pathlib import Path

# Add parent directories to path for shared utilities
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from core.data_loader import DataLoader
from Features.Regression.models import RegressionModels
from Features.Regression.config import TEST_SIZE, RANDOM_STATE, SAMPLE_RATINGS, ALL_GENRES


def prepare_data(df_ratings, df_movies):
    """Prepare features and target for regression."""
    print("\n[DATA PREP] Preparing regression data...")

    # Sample data
    if len(df_ratings) > SAMPLE_RATINGS:
        df_ratings = df_ratings.sample(n=SAMPLE_RATINGS, random_state=RANDOM_STATE)

    # Merge ratings with movie info
    df = df_ratings.merge(df_movies[['movieId', 'genres', 'title']], on='movieId')

    # Parse genres
    df['genres_list'] = df['genres'].apply(lambda x: x.split('|') if isinstance(x, str) else [])

    # Feature engineering
    features_list = []

    # User statistics
    user_avg_rating = df.groupby('userId')['rating'].mean()
    user_rating_std = df.groupby('userId')['rating'].std().fillna(0)
    user_rating_count = df.groupby('userId')['rating'].count()

    features_list.append(user_avg_rating.rename('user_avg_rating'))
    features_list.append(user_rating_std.rename('user_rating_std'))
    features_list.append(user_rating_count.rename('user_rating_count'))

    # Movie statistics
    movie_avg_rating = df.groupby('movieId')['rating'].mean()
    movie_rating_count = df.groupby('movieId')['rating'].count()

    # Genre features
    for genre in ALL_GENRES:
        # User preference for genre
        user_genre_avg = df.groupby('userId').apply(
            lambda x: x[x['genres_list'].apply(lambda g: genre in g)]['rating'].mean() if any(x['genres_list'].apply(lambda g: genre in g)) else 0,
            include_groups=False
        )
        features_list.append(user_genre_avg.rename(f"user_{genre}_avg"))

        # Movie genre presence
        has_genre = df.groupby('movieId').apply(
            lambda x: 1 if genre in x.iloc[0]['genres_list'] else 0,
            include_groups=False
        ).astype(int)

    # Global bias
    global_avg = df['rating'].mean()

    # Combine features
    X_user = pd.concat(features_list, axis=1).fillna(0)

    # Map user features to each row based on userId
    X_combined = X_user.loc[df['userId'].values].reset_index(drop=True)

    y = df['rating'].values

    print(f"  Features shape: {X_combined.shape}")
    print(f"  Target shape: {y.shape}")

    return X_combined, y


def main():
    """Main training pipeline."""
    print("\n" + "="*60)
    print("REGRESSION TASK - Member 2")
    print("="*60)

    # Load data
    loader = DataLoader()
    df_ratings = loader.ratings
    df_movies = loader.movies

    # Prepare data
    X, y = prepare_data(df_ratings, df_movies)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    print(f"\nTrain shape: {X_train.shape}")
    print(f"Test shape: {X_test.shape}")
    print(f"Target range: [{y.min():.1f}, {y.max():.1f}]")

    # Train models
    reg_models = RegressionModels()
    results = reg_models.train_all(X_train, y_train, X_test, y_test)

    # Save best models
    reg_models.save_all_models()

    # Save scaler
    from pathlib import Path
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(exist_ok=True)
    import joblib
    joblib.dump(scaler, models_dir / "scaler.pkl")
    print(f"✓ Saved scaler to {models_dir / 'scaler.pkl'}")

    print("\n" + "="*60)
    print("✓ Regression training complete!")
    print("="*60)


if __name__ == "__main__":
    main()
