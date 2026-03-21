"""Regression - Train & Save Model (Simplified)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

from core.data_loader import DataLoader
from Features.Regression.config import ALL_GENRES, MODELS_DIR, RANDOM_STATE, SAMPLE_RATINGS


def load_and_prepare_data():
    """Load and prepare data for regression."""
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

def create_features_and_targets(df):
    """Create features and target from rating data."""
    print("Creating features...")
    features = []
    ratings = []

    # For each rating
    for idx, row in df.iterrows():
        user_id = row['userId']
        user_ratings = df[df['userId'] == user_id]

        # Feature 1: User average rating
        user_avg = user_ratings['rating'].mean()

        # Feature 2: User rating std deviation
        user_std = user_ratings['rating'].std() if len(user_ratings) > 1 else 0.0

        # Feature 3: User count of ratings
        user_count = len(user_ratings)

        # Features 4-23: Average rating for each genre
        feature_vector = [user_avg, user_std, user_count]

        for genre in ALL_GENRES:
            genre_ratings = user_ratings[user_ratings['genres_list'].apply(lambda g: genre in g)]['rating']
            if len(genre_ratings) > 0:
                genre_avg = genre_ratings.mean()
            else:
                genre_avg = 0.0
            feature_vector.append(genre_avg)

        features.append(feature_vector)
        ratings.append(row['rating'])

    X = np.array(features)
    y = np.array(ratings)

    print(f"Features shape: {X.shape}")
    print(f"Rating range: [{y.min():.1f}, {y.max():.1f}]")

    return X, y

def train_and_save_model(X, y):
    """Train RandomForest and save model."""
    print("Training RandomForest...")

    model = RandomForestRegressor(
        n_estimators=50,
        max_depth=10,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    model.fit(X, y)

    # Save model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / 'random_forest_best.pkl'
    joblib.dump(model, model_path)
    print(f"✓ Model saved: {model_path}")

    # Test RMSE
    predictions = model.predict(X)
    rmse = np.sqrt(np.mean((predictions - y) ** 2))
    print(f"✓ RMSE: {rmse:.2f}")

    return model

def main():
    """Main pipeline."""
    print("\n" + "="*60)
    print("REGRESSION: Predict Movie Rating")
    print("="*60)

    # Load data
    df = load_and_prepare_data()

    # Create features and targets
    X, y = create_features_and_targets(df)

    # Train and save
    model = train_and_save_model(X, y)

    print("\n✓ Regression training complete!")

if __name__ == "__main__":
    main()
