"""Recommendation - Train & Save Hybrid Model (Aligned with ML.ipynb)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import joblib

from core.data_loader import DataLoader
from Features.Recommendation.config import (
    ALL_GENRES, MODELS_DIR, RANDOM_STATE, SAMPLE_RATINGS,
    RECOMMENDATION_PARAMS, COLLABORATIVE_RATIO, CONTENT_RATIO
)


def load_and_prepare_data():
    """Load and prepare data for recommendation."""
    print("Loading data...")
    loader = DataLoader()
    df_ratings = loader.load_ratings_sample(nrows=SAMPLE_RATINGS)
    df_movies = loader.movies
    df_genome = loader.genome_scores

    # Merge ratings with movie info
    df = df_ratings.merge(df_movies[['movieId', 'genres', 'title']], on='movieId')
    df['genres_list'] = df['genres'].apply(lambda x: x.split('|') if isinstance(x, str) else [])

    # Merge with genome scores for tag preferences
    df_genome_agg = df_genome.groupby('movieId')['relevance'].mean().reset_index()
    df_genome_agg.rename(columns={'relevance': 'avg_tag_score'}, inplace=True)
    df = df.merge(df_genome_agg, on='movieId', how='left')
    df['avg_tag_score'].fillna(0, inplace=True)

    return df

def build_collaborative_matrix(df):
    """Build movie-user collaborative filtering matrix."""
    print("Building collaborative filtering matrix...")

    # Pivot: movies as rows, users as columns, ratings as values
    movie_user_matrix = df.pivot_table(
        index='movieId',
        columns='userId',
        values='rating',
        fill_value=0
    )

    print(f"Collaborative matrix shape: {movie_user_matrix.shape}")
    return movie_user_matrix

def build_content_features(df):
    """Build movie content feature matrix (matching ML.ipynb)."""
    print("Building content features...")

    # Get unique movies
    movies_unique = df[['movieId', 'genres_list', 'avg_tag_score']].drop_duplicates(subset=['movieId']).copy()
    movies_unique = movies_unique.reset_index(drop=True)

    n_movies = len(movies_unique)

    # Compute movie statistics
    movie_stats = df.groupby('movieId').agg({
        'rating': ['mean', 'count'],
    }).reset_index()
    movie_stats.columns = ['movieId', 'movie_avg_rating', 'movie_num_ratings']
    movies_unique = movies_unique.merge(movie_stats, on='movieId', how='left')

    # Genre dummies (20 columns)
    genre_cols = []
    for genre in ALL_GENRES:
        genre_cols.append(f'genre_{genre}')
        movies_unique[f'genre_{genre}'] = movies_unique['genres_list'].apply(
            lambda x: 1 if genre in x else 0
        )

    # Trend score: recent ratings (top 15% most recent)
    timestamp_cutoff = df['timestamp'].quantile(0.85)
    df_recent = df[df['timestamp'] >= timestamp_cutoff]
    recent_stats = df_recent.groupby('movieId').agg({
        'rating': ['mean', 'count'],
    }).reset_index()
    recent_stats.columns = ['movieId', 'recent_avg_rating', 'recent_num_ratings']
    recent_stats['recent_avg_rating'].fillna(0, inplace=True)
    recent_stats['recent_num_ratings'].fillna(0, inplace=True)
    movies_unique = movies_unique.merge(recent_stats, on='movieId', how='left')

    # Trend score
    movies_unique['trend_score'] = (
        movies_unique['recent_avg_rating'] * np.log1p(movies_unique['recent_num_ratings'])
    )
    movies_unique['trend_score'].fillna(0, inplace=True)

    # Build feature matrix
    feature_cols = (
        ['movie_avg_rating', 'movie_num_ratings', 'avg_tag_score'] +
        genre_cols +
        ['trend_score']
    )

    content_features = movies_unique[feature_cols].values

    print(f"Content features shape: {content_features.shape}")
    return content_features, movies_unique['movieId'].values

def train_and_save_hybrid_model(collab_matrix, content_features, movie_ids_content):
    """Train and save hybrid recommendation model (matching ML.ipynb)."""
    print("Training hybrid recommendation model...")

    # Scale both matrices
    scaler_collab = StandardScaler()
    collab_scaled = scaler_collab.fit_transform(collab_matrix.T)  # Transpose for scaling
    collab_scaled = collab_scaled.T

    scaler_content = StandardScaler()
    content_scaled = scaler_content.fit_transform(content_features)

    # Align matrices by movieId
    collab_movie_ids = collab_matrix.index.values
    content_movie_ids = movie_ids_content

    # Keep only movies present in both
    common_movies = np.intersect1d(collab_movie_ids, content_movie_ids)
    collab_idx = np.isin(collab_movie_ids, common_movies)
    content_idx = np.isin(content_movie_ids, common_movies)

    collab_aligned = collab_scaled[collab_idx]
    content_aligned = content_scaled[content_idx]

    print(f"Aligned matrix shape: collaborative={collab_aligned.shape}, content={content_aligned.shape}")

    # Combine with weighted hybrid approach - concatenate features
    # Weight each set and concatenate
    collab_weighted = collab_aligned * COLLABORATIVE_RATIO
    content_weighted = content_aligned * CONTENT_RATIO

    hybrid_matrix = np.hstack([collab_weighted, content_weighted])

    print(f"Hybrid matrix shape: {hybrid_matrix.shape}")

    # Train KNN on hybrid matrix
    knn_model = NearestNeighbors(
        n_neighbors=RECOMMENDATION_PARAMS['knn']['n_neighbors'],
        metric=RECOMMENDATION_PARAMS['knn']['metric'],
        algorithm=RECOMMENDATION_PARAMS['knn']['algorithm'],
        n_jobs=-1
    )
    knn_model.fit(hybrid_matrix)

    # Package everything
    recommendation_model = {
        'knn': knn_model,
        'hybrid_matrix': hybrid_matrix,
        'movie_ids': common_movies,
        'scaler_collab': scaler_collab,
        'scaler_content': scaler_content,
        'collab_ratio': COLLABORATIVE_RATIO,
        'content_ratio': CONTENT_RATIO,
    }

    # Save
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / 'hybrid_recommendation_best.pkl'
    joblib.dump(recommendation_model, model_path)
    print(f"[OK] Model saved: {model_path}")
    print(f"[OK] Model contains {len(common_movies)} movies")

    return recommendation_model

def main():
    """Main pipeline."""
    print("\n" + "="*60)
    print("RECOMMENDATION: Hybrid Movie Recommendation System")
    print("="*60)

    # Load data
    df = load_and_prepare_data()

    # Build matrices
    collab_matrix = build_collaborative_matrix(df)
    content_features, movie_ids_content = build_content_features(df)

    # Train and save
    model = train_and_save_hybrid_model(collab_matrix, content_features, movie_ids_content)

    print("\n[OK] Recommendation training complete!")

if __name__ == "__main__":
    main()
