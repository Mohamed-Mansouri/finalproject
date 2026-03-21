"""Classification - Train & Save Model (Simplified)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib

from core.data_loader import DataLoader
from Features.Classification.config import ALL_GENRES, MODELS_DIR, RANDOM_STATE, SAMPLE_RATINGS

def load_and_prepare_data():
    """Load and prepare data for classification."""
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
    """Create features and target from user data."""
    print("Creating features...")
    features = []
    targets = []

    # For each user
    for user_id in df['userId'].unique():
        user_ratings = df[df['userId'] == user_id]

        if len(user_ratings) < 5:  # Skip users with few ratings
            continue

        # Feature vector for each genre
        feature_vector = []
        for genre in ALL_GENRES:
            genre_mask = user_ratings['genres_list'].apply(lambda g: genre in g)
            genre_ratings = user_ratings[genre_mask]['rating']

            # Average rating for this genre
            avg = genre_ratings.mean() if len(genre_ratings) > 0 else 0.0
            feature_vector.append(avg)

            # Proportion of ratings in this genre
            prop = len(genre_ratings) / len(user_ratings) if len(user_ratings) > 0 else 0.0
            feature_vector.append(prop)

        # Add user statistics
        user_avg = user_ratings['rating'].mean()
        user_count = len(user_ratings)
        feature_vector.extend([user_avg, user_count])

        features.append(feature_vector)

        # Target: most watched genre
        most_watched = None
        max_count = 0
        for genre in ALL_GENRES:
            count = user_ratings['genres_list'].apply(lambda g: genre in g).sum()
            if count > max_count:
                max_count = count
                most_watched = genre

        if most_watched:
            targets.append(ALL_GENRES.index(most_watched))

    X = np.array(features)
    y = np.array(targets)

    print(f"Features shape: {X.shape}")
    print(f"Classes: {len(set(y))}")

    return X, y

def train_and_save_model(X, y):
    """Train Decision Tree and save model."""
    print("Training Decision Tree...")

    model = DecisionTreeClassifier(
        max_depth=10,
        min_samples_split=5,
        random_state=RANDOM_STATE
    )
    model.fit(X, y)

    # Save model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / 'svm_best.pkl'
    joblib.dump(model, model_path)
    print(f"✓ Model saved: {model_path}")

    # Calculate accuracy
    accuracy = model.score(X, y)
    print(f"✓ Training Accuracy: {accuracy:.2%}")

    return model

def main():
    """Main pipeline."""
    print("\n" + "="*60)
    print("CLASSIFICATION: Predict User's Favorite Genre")
    print("="*60)

    # Load data
    df = load_and_prepare_data()

    # Create features and targets
    X, y = create_features_and_targets(df)

    # Train and save
    model = train_and_save_model(X, y)

    print("\n✓ Classification training complete!")

if __name__ == "__main__":
    main()
