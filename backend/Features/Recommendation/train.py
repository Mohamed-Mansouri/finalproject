"""Recommendation - Train & Save Models (Simplified)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
import joblib

from core.data_loader import DataLoader
from Features.Recommendation.config import ALL_GENRES, MODELS_DIR, RANDOM_STATE, SAMPLE_RATINGS


def load_and_prepare_data():
    """Load and prepare data for recommendation."""
    print("Loading data...")
    loader = DataLoader()
    df_ratings = loader.ratings
    df_movies = loader.movies

    # Sample data
    print(f"Sampling {SAMPLE_RATINGS} ratings...")
    df_ratings = df_ratings.sample(n=SAMPLE_RATINGS, random_state=RANDOM_STATE)

    # Merge ratings with movie genres
    df = df_ratings.merge(df_movies[['movieId', 'genres', 'title']], on='movieId')
    df['genres_list'] = df['genres'].apply(lambda x: x.split('|') if isinstance(x, str) else [])

    return df

def build_user_item_matrix(df):
    """Build sparse user-item rating matrix."""
    print("Building user-item matrix...")

    # Map user and movie IDs to indices
    user_ids = df['userId'].unique()
    movie_ids = df['movieId'].unique()

    user_map = {uid: i for i, uid in enumerate(user_ids)}
    movie_map = {mid: i for i, mid in enumerate(movie_ids)}

    # Create matrix
    n_users = len(user_ids)
    n_movies = len(movie_ids)

    user_item_matrix = np.zeros((n_users, n_movies))

    for _, row in df.iterrows():
        user_idx = user_map[row['userId']]
        movie_idx = movie_map[row['movieId']]
        user_item_matrix[user_idx, movie_idx] = row['rating']

    print(f"Matrix shape: {user_item_matrix.shape}")
    return user_item_matrix

def build_content_features(df):
    """Build movie-genre content feature matrix."""
    print("Building content features...")

    movies_unique = df[['movieId', 'genres_list']].drop_duplicates(subset=['movieId'])
    n_movies = len(movies_unique)

    content_features = np.zeros((n_movies, len(ALL_GENRES)))

    for idx, (movie_id, genres) in enumerate(zip(movies_unique['movieId'].values, movies_unique['genres_list'].values)):
        for genre in genres:
            if genre in ALL_GENRES:
                genre_idx = ALL_GENRES.index(genre)
                content_features[idx, genre_idx] = 1

    print(f"Content features shape: {content_features.shape}")
    return content_features

def train_and_save_hybrid_model(user_item_matrix, content_features):
    """Train and save hybrid recommendation model."""
    print("Training hybrid model...")

    # Apply SVD for collaborative filtering
    svd = TruncatedSVD(n_components=50, random_state=RANDOM_STATE)
    user_vectors = svd.fit_transform(user_item_matrix)

    # Train KNN on user vectors
    knn = NearestNeighbors(n_neighbors=5, metric='cosine')
    knn.fit(user_vectors)

    # Content similarity matrix
    content_similarity = cosine_similarity(content_features)

    # Package everything
    hybrid_model = {
        'svd': svd,
        'user_vectors': user_vectors,
        'knn': knn,
        'user_item_matrix': user_item_matrix,
        'content_similarity': content_similarity,
    }

    # Save
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / 'hybrid_best.pkl'
    joblib.dump(hybrid_model, model_path)
    print(f"✓ Model saved: {model_path}")

    return hybrid_model

def main():
    """Main pipeline."""
    print("\n" + "="*60)
    print("RECOMMENDATION: Suggest Movies to Users")
    print("="*60)

    # Load data
    df = load_and_prepare_data()

    # Build matrices
    user_item_matrix = build_user_item_matrix(df)
    content_features = build_content_features(df)

    # Train and save
    model = train_and_save_hybrid_model(user_item_matrix, content_features)

    print("\n✓ Recommendation training complete!")

if __name__ == "__main__":
    main()
