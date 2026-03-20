"""Training script for Recommendation Task - Member 4."""

import sys
from pathlib import Path

# Add parent directories to path for shared utilities
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import StandardScaler

from core.data_loader import DataLoader
from Features.Recommendation.models import RecommendationModels
from Features.Recommendation.config import RANDOM_STATE, SAMPLE_RATINGS, ALL_GENRES


def prepare_data(df_ratings, df_movies):
    """Prepare data for recommendation system."""
    print("\n[DATA PREP] Preparing recommendation data...")

    # Sample data
    if len(df_ratings) > SAMPLE_RATINGS:
        df_ratings = df_ratings.sample(n=SAMPLE_RATINGS, random_state=RANDOM_STATE)

    # Merge ratings with movie info
    df = df_ratings.merge(df_movies[['movieId', 'genres', 'title']], on='movieId')

    # Parse genres
    df['genres_list'] = df['genres'].apply(lambda x: x.split('|') if isinstance(x, str) else [])

    # Create user-item matrix for collaborative filtering
    user_idx = pd.factorize(df['userId'])[0]
    movie_idx = pd.factorize(df['movieId'])[0]

    user_item_matrix = csr_matrix(
        (df['rating'].values, (user_idx, movie_idx)),
        shape=(len(set(user_idx)), len(set(movie_idx)))
    ).toarray()

    print(f"  User-item matrix shape: {user_item_matrix.shape}")

    # Create content features (movie-genre matrix)
    # Get unique movies and their genres
    movies_unique = df[['movieId', 'genres_list']].drop_duplicates(subset=['movieId'])
    movie_idx_map = {mid: i for i, mid in enumerate(movies_unique['movieId'].values)}

    content_features = np.zeros((len(movie_idx_map), len(ALL_GENRES)))

    for movie_id, genres in zip(movies_unique['movieId'].values, movies_unique['genres_list'].values):
        idx = movie_idx_map[movie_id]
        for genre in genres:
            if genre in ALL_GENRES:
                genre_idx = ALL_GENRES.index(genre)
                content_features[idx, genre_idx] = 1

    print(f"  Content features shape: {content_features.shape}")
    print(f"  User-item sparsity: {(user_item_matrix == 0).sum() / user_item_matrix.size:.2%}")

    return user_item_matrix, content_features


def main():
    """Main training pipeline."""
    print("\n" + "="*60)
    print("RECOMMENDATION TASK - Member 4")
    print("="*60)

    # Load data
    loader = DataLoader()
    df_ratings = loader.ratings
    df_movies = loader.movies

    # Prepare data
    user_item_matrix, content_features = prepare_data(df_ratings, df_movies)

    # Train models
    reco_models = RecommendationModels()
    results = reco_models.train_all(user_item_matrix, content_features)

    # Save best models
    reco_models.save_all_models()

    print("\n" + "="*60)
    print("✓ Recommendation training complete!")
    print("="*60)

    # Example recommendations
    print("\n[EXAMPLE] Sample recommendations:")
    try:
        collab_recs = reco_models.recommend_collaborative(0, n_recommendations=5)
        print(f"  Collaborative filtering (user 0): {collab_recs}")

        if len(content_features) > 0:
            content_recs = reco_models.recommend_content(0, n_recommendations=5)
            print(f"  Content-based (movie 0): {content_recs}")

        hybrid_recs = reco_models.recommend_hybrid(0, 0, n_recommendations=5)
        print(f"  Hybrid (user 0, movie 0): {hybrid_recs}")
    except Exception as e:
        print(f"  Note: Example recommendations skipped ({str(e)})")


if __name__ == "__main__":
    main()
