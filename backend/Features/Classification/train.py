"""Training script for Classification Task - Member 1."""

import sys
from pathlib import Path

# Add parent directories to path for shared utilities
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from core.data_loader import DataLoader
from Features.Classification.models import ClassificationModels
from Features.Classification.config import TEST_SIZE, RANDOM_STATE, SAMPLE_RATINGS, ALL_GENRES


def prepare_data(df_ratings, df_movies):
    """Prepare features and target for classification."""
    print("\n[DATA PREP] Preparing classification data...")

    # Sample data
    if len(df_ratings) > SAMPLE_RATINGS:
        df_ratings = df_ratings.sample(n=SAMPLE_RATINGS, random_state=RANDOM_STATE)

    # Merge ratings with movie genres
    df = df_ratings.merge(df_movies[['movieId', 'genres']], on='movieId')

    # Parse genres
    df['genres_list'] = df['genres'].apply(lambda x: x.split('|') if isinstance(x, str) else [])

    # Target: top genre (first genre)
    df['top_genre'] = df['genres_list'].apply(lambda x: x[0] if len(x) > 0 else "(no genres listed)")

    # Filter valid genres
    df = df[df['top_genre'].isin(ALL_GENRES)].copy()

    # Feature engineering
    features_list = []

    for genre in ALL_GENRES:
        # Average rating by user for this genre
        user_genre_avg = df.groupby('userId').apply(
            lambda x: x[x['genres_list'].apply(lambda g: genre in g)]['rating'].mean(),
            include_groups=False
        )
        features_list.append(user_genre_avg.rename(f"avg_{genre}"))

        # Proportion of ratings in this genre
        user_genre_prop = df.groupby('userId').apply(
            lambda x: (x['genres_list'].apply(lambda g: genre in g).sum() / len(x)) if len(x) > 0 else 0,
            include_groups=False
        )
        features_list.append(user_genre_prop.rename(f"prop_{genre}"))

    # Additional features
    user_stats = df.groupby('userId').agg({
        'rating': ['mean', 'std', 'count'],
        'timestamp': ['max', 'min']
    }).fillna(0)
    user_stats.columns = ['rating_mean', 'rating_std', 'rating_count', 'timestamp_max', 'timestamp_min']
    features_list.append(user_stats['rating_mean'].rename('user_avg_rating'))
    features_list.append(user_stats['rating_count'].rename('user_movie_count'))

    X = pd.concat(features_list, axis=1).fillna(0)

    # Target
    y = df.groupby('userId')['top_genre'].agg(lambda x: x.mode()[0] if len(x.mode()) > 0 else "(no genres listed)")
    y = y[X.index]

    # Align
    common_users = X.index.intersection(y.index)
    X = X.loc[common_users]
    y = y.loc[common_users]

    # Filter out rare genres (appear in < 2 users) for stratified split
    genre_counts = y.value_counts()
    valid_genres = genre_counts[genre_counts >= 2].index
    mask = y.isin(valid_genres)
    X = X[mask]
    y = y[mask]

    print(f"  Features shape: {X.shape}")
    print(f"  Target shape: {y.shape}")
    print(f"  Classes: {y.nunique()}")

    return X, y


def main():
    """Main training pipeline."""
    print("\n" + "="*60)
    print("CLASSIFICATION TASK - Member 1")
    print("="*60)

    # Load data
    loader = DataLoader()
    df_ratings = loader.ratings
    df_movies = loader.movies

    # Prepare data
    X, y = prepare_data(df_ratings, df_movies)

    # Encode target
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train-test split (stratified to ensure all classes in both sets)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(sss.split(X_scaled, y_encoded))
    X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
    y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]

    print(f"\nTrain shape: {X_train.shape}")
    print(f"Test shape: {X_test.shape}")

    # Train models
    clf_models = ClassificationModels()
    results = clf_models.train_all(X_train, y_train, X_test, y_test)

    # Save best model
    clf_models.save_all_models()

    # Save scaler
    from pathlib import Path
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(exist_ok=True)
    import joblib
    joblib.dump(scaler, models_dir / "scaler.pkl")
    print(f"✓ Saved scaler to {models_dir / 'scaler.pkl'}")

    print("\n" + "="*60)
    print("✓ Classification training complete!")
    print("="*60)


if __name__ == "__main__":
    main()
