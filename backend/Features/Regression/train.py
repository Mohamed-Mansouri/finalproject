"""Regression - Train & Save Models (Aligned with ML.ipynb)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import joblib

from core.data_loader import DataLoader
from Features.Regression.config import (
    ALL_GENRES, MODELS_DIR, RANDOM_STATE, SAMPLE_RATINGS,
    REGRESSION_PARAMS, TEST_SIZE
)


def load_and_prepare_data():
    """Load and prepare data for regression."""
    print("Loading data...")
    loader = DataLoader()
    df_ratings = loader.load_ratings_sample(nrows=SAMPLE_RATINGS)
    df_movies = loader.movies

    # Merge with genres
    df = df_ratings.merge(df_movies[['movieId', 'genres']], on='movieId')
    df['genres_list'] = df['genres'].apply(lambda x: x.split('|') if isinstance(x, str) else [])

    return df

def create_features_and_targets(df):
    """Create features and target from rating data (matching ML.ipynb)."""
    print("Creating features...")
    features = []
    ratings = []

    # Precompute user and movie statistics
    user_stats = df.groupby('userId')['rating'].agg(['mean', 'std', 'min', 'max', 'count']).reset_index()
    user_stats.columns = ['userId', 'user_avg', 'user_std', 'user_min', 'user_max', 'user_count']
    user_stats['user_std'].fillna(0, inplace=True)

    movie_stats = df.groupby('movieId')['rating'].agg(['mean', 'std', 'min', 'max', 'count']).reset_index()
    movie_stats.columns = ['movieId', 'movie_avg', 'movie_std', 'movie_min', 'movie_max', 'movie_count']
    movie_stats['movie_std'].fillna(0, inplace=True)

    # Global mean
    global_mean = df['rating'].mean()

    # Merge stats
    df = df.merge(user_stats, on='userId', how='left')
    df = df.merge(movie_stats, on='movieId', how='left')

    # Genre dummies
    genre_dummies = df[['movieId', 'genres_list']].drop_duplicates('movieId').copy()
    for genre in ALL_GENRES:
        genre_dummies[f'genre_{genre}'] = genre_dummies['genres_list'].apply(lambda x: 1 if genre in x else 0)
    genre_dummies = genre_dummies[['movieId'] + [f'genre_{g}' for g in ALL_GENRES]]
    df = df.merge(genre_dummies, on='movieId', how='left')

    # Temporal features
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
    df['year'] = df['timestamp'].dt.year
    df['month'] = df['timestamp'].dt.month
    df['dayofweek'] = df['timestamp'].dt.dayofweek

    # For each rating
    for idx, row in df.iterrows():
        user_id = row['userId']
        movie_id = row['movieId']

        # User stats
        user_avg = row['user_avg']
        user_std = row['user_std']
        user_count = row['user_count']

        # Movie stats
        movie_avg = row['movie_avg']
        movie_std = row['movie_std']
        movie_count = row['movie_count']

        # Bias features
        user_bias = user_avg - global_mean
        movie_bias = movie_avg - global_mean
        user_movie_bias = user_bias + movie_bias

        # Popularity features (normalize to 0-1)
        max_count = df['movie_count'].max()
        movie_popularity = movie_count / max_count if max_count > 0 else 0.0
        log_movie_popularity = np.log1p(movie_count)

        # Activity features
        log_user_activity = np.log1p(user_count)
        activity_popularity_ratio = user_count / (movie_count + 1)

        # Cross feature
        user_movie_interaction = user_avg * movie_avg

        # Build feature vector
        feature_vector = [
            user_avg, user_std, user_count,
            movie_avg, movie_std, movie_count,
            user_bias, movie_bias, user_movie_bias,
            movie_popularity, log_movie_popularity,
            log_user_activity, activity_popularity_ratio,
            user_movie_interaction,
        ]

        # Add genre dummies
        for genre in ALL_GENRES:
            feature_vector.append(row[f'genre_{genre}'])

        # Add temporal features
        feature_vector.extend([row['year'], row['month'], row['dayofweek']])

        features.append(feature_vector)
        ratings.append(row['rating'])

    X = np.array(features)
    y = np.array(ratings)

    print(f"Features shape: {X.shape}")
    print(f"Rating range: [{y.min():.1f}, {y.max():.1f}]")

    return X, y

def train_and_save_models(X, y):
    """Train all 3 models and save them."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # 1. Ridge Regression
    print("\n[1/3] Training Ridge Regression...")
    scaler_ridge = StandardScaler()
    X_train_scaled = scaler_ridge.fit_transform(X_train)
    X_test_scaled = scaler_ridge.transform(X_test)

    ridge_model = Ridge(alpha=REGRESSION_PARAMS['ridge']['alpha'])
    ridge_model.fit(X_train_scaled, y_train)
    y_pred_ridge = ridge_model.predict(X_test_scaled)
    rmse_ridge = np.sqrt(np.mean((y_pred_ridge - y_test) ** 2))
    mse_ridge = np.mean((y_pred_ridge - y_test) ** 2)

    ridge_path = MODELS_DIR / 'ridge_best.pkl'
    joblib.dump({'model': ridge_model, 'scaler': scaler_ridge}, ridge_path)
    print(f"[OK] Ridge - MSE: {mse_ridge:.4f}, RMSE: {rmse_ridge:.4f}")
    results['ridge'] = rmse_ridge

    # 2. Polynomial Ridge Regression
    print("\n[2/3] Training Polynomial Ridge Regression...")
    scaler_poly = StandardScaler()
    X_train_scaled_poly = scaler_poly.fit_transform(X_train)
    X_test_scaled_poly = scaler_poly.transform(X_test)

    poly_pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=REGRESSION_PARAMS['polynomial']['degree'])),
        ('ridge', Ridge(alpha=REGRESSION_PARAMS['polynomial']['alpha']))
    ])
    poly_pipeline.fit(X_train_scaled_poly, y_train)
    y_pred_poly = poly_pipeline.predict(X_test_scaled_poly)
    rmse_poly = np.sqrt(np.mean((y_pred_poly - y_test) ** 2))
    mse_poly = np.mean((y_pred_poly - y_test) ** 2)

    poly_path = MODELS_DIR / 'polynomial_ridge_best.pkl'
    joblib.dump({'model': poly_pipeline, 'scaler': scaler_poly}, poly_path)
    print(f"[OK] Polynomial Ridge - MSE: {mse_poly:.4f}, RMSE: {rmse_poly:.4f}")
    results['polynomial_ridge'] = rmse_poly

    # 3. Random Forest Regressor
    print("\n[3/3] Training Random Forest Regressor...")
    rf_model = RandomForestRegressor(
        n_estimators=REGRESSION_PARAMS['random_forest']['n_estimators'],
        max_depth=REGRESSION_PARAMS['random_forest']['max_depth'],
        min_samples_split=REGRESSION_PARAMS['random_forest']['min_samples_split'],
        min_samples_leaf=REGRESSION_PARAMS['random_forest']['min_samples_leaf'],
        max_features=REGRESSION_PARAMS['random_forest']['max_features'],
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    rmse_rf = np.sqrt(np.mean((y_pred_rf - y_test) ** 2))
    mse_rf = np.mean((y_pred_rf - y_test) ** 2)

    rf_path = MODELS_DIR / 'random_forest_best.pkl'
    joblib.dump(rf_model, rf_path)
    print(f"[OK] Random Forest - MSE: {mse_rf:.4f}, RMSE: {rmse_rf:.4f}")
    results['random_forest'] = rmse_rf

    return results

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
    results = train_and_save_models(X, y)

    # Summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY (Lower RMSE is better)")
    print("="*60)
    for model_name, rmse in sorted(results.items(), key=lambda x: x[1]):
        print(f"{model_name.upper():<20} RMSE: {rmse:.4f}")

    best_model = min(results.items(), key=lambda x: x[1])
    print(f"\nBest model: {best_model[0].upper()} (RMSE: {best_model[1]:.4f})")
    print("\n[OK] Regression training complete!")

if __name__ == "__main__":
    main()
