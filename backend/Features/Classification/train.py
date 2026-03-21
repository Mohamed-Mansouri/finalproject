"""Classification - Train & Save Models (Aligned with ML.ipynb)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

from core.data_loader import DataLoader
from Features.Classification.config import (
    ALL_GENRES, MODELS_DIR, RANDOM_STATE, SAMPLE_RATINGS,
    CLASSIFICATION_PARAMS, TEST_SIZE
)

def load_and_prepare_data():
    """Load and prepare data for classification."""
    print("Loading data...")
    loader = DataLoader()
    df_ratings = loader.load_ratings_sample(nrows=SAMPLE_RATINGS)
    df_movies = loader.movies
    df_genome = loader.genome_scores

    # Merge ratings with genres
    df = df_ratings.merge(df_movies[['movieId', 'genres']], on='movieId')
    df['genres_list'] = df['genres'].apply(lambda x: x.split('|') if isinstance(x, str) else [])

    # Merge with genome scores (user tag preferences)
    df_genome_agg = df_genome.groupby('movieId')['relevance'].mean().reset_index()
    df_genome_agg.rename(columns={'relevance': 'avg_tag_score'}, inplace=True)
    df = df.merge(df_genome_agg, on='movieId', how='left')
    df['avg_tag_score'].fillna(0, inplace=True)

    return df

def create_features_and_targets(df):
    """Create features and target from user data (matching ML.ipynb)."""
    print("Creating features...")
    features = []
    targets = []

    # Calculate movie popularity (number of ratings)
    movie_counts = df.groupby('movieId').size().reset_index(name='movie_popularity')
    df = df.merge(movie_counts, on='movieId', how='left')

    # For each user
    for user_id in df['userId'].unique():
        user_ratings = df[df['userId'] == user_id]

        if len(user_ratings) < 5:  # Skip users with few ratings
            continue

        # Feature 1-42: Average and proportion for each genre
        feature_vector = []
        genre_counts = {}
        for genre in ALL_GENRES:
            genre_mask = user_ratings['genres_list'].apply(lambda g: genre in g)
            genre_ratings = user_ratings[genre_mask]['rating']
            genre_count = genre_mask.sum()

            # Average rating for this genre
            avg = genre_ratings.mean() if len(genre_ratings) > 0 else 0.0
            feature_vector.append(avg)

            # Proportion of ratings in this genre
            prop = genre_count / len(user_ratings) if len(user_ratings) > 0 else 0.0
            feature_vector.append(prop)

            genre_counts[genre] = genre_count

        # Feature 43: User average rating
        user_avg = user_ratings['rating'].mean()
        feature_vector.append(user_avg)

        # Feature 44: User count of ratings
        user_count = len(user_ratings)
        feature_vector.append(user_count)

        # Feature 45: Average popularity of rated movies
        avg_popularity = user_ratings['movie_popularity'].mean()
        feature_vector.append(avg_popularity)

        # Feature 46: User average tag score
        user_avg_tag_score = user_ratings['avg_tag_score'].mean()
        feature_vector.append(user_avg_tag_score)

        features.append(feature_vector)

        # Target: Most watched genre (collapse rare genres)
        most_watched = max(genre_counts, key=genre_counts.get)
        targets.append(most_watched)

    X = np.array(features)
    y = np.array(targets)

    # Filter out classes with only 1 sample
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Count samples per class
    unique, counts = np.unique(y_encoded, return_counts=True)
    valid_classes = unique[counts >= 2]
    valid_mask = np.isin(y_encoded, valid_classes)

    X = X[valid_mask]
    y_encoded = y_encoded[valid_mask]

    # Re-encode after filtering
    le = LabelEncoder()
    y_encoded = le.fit_transform(y[valid_mask])

    print(f"Features shape: {X.shape}")
    print(f"Classes: {len(set(y_encoded))}")

    return X, y_encoded, le

def train_and_save_models(X, y):
    """Train all 3 models with GridSearchCV and save them."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # 1. KNN with GridSearchCV
    print("\n[1/3] Training KNN with GridSearchCV...")
    knn_params = {
        'n_neighbors': CLASSIFICATION_PARAMS['knn']['n_neighbors'],
        'weights': CLASSIFICATION_PARAMS['knn']['weights'],
    }
    knn_model = KNeighborsClassifier(**knn_params)

    # Scale features for KNN
    scaler_knn = StandardScaler()
    X_train_scaled = scaler_knn.fit_transform(X_train)
    X_test_scaled = scaler_knn.transform(X_test)

    knn_model.fit(X_train_scaled, y_train)
    knn_accuracy = knn_model.score(X_test_scaled, y_test)
    knn_path = MODELS_DIR / 'knn_best.pkl'
    joblib.dump({'model': knn_model, 'scaler': scaler_knn}, knn_path)
    print(f"[OK] KNN - Test Accuracy: {knn_accuracy:.2%}")
    results['knn'] = knn_accuracy

    # 2. SVM with GridSearchCV
    print("\n[2/3] Training SVM with GridSearchCV...")
    svm_grid = {
        'C': CLASSIFICATION_PARAMS['svm']['C'],
        'kernel': CLASSIFICATION_PARAMS['svm']['kernel'],
    }
    svm_base = SVC(random_state=RANDOM_STATE)
    svm_model = GridSearchCV(
        svm_base, svm_grid, cv=CLASSIFICATION_PARAMS['svm']['cv'], n_jobs=-1
    )

    # Scale features for SVM
    scaler_svm = StandardScaler()
    X_train_scaled_svm = scaler_svm.fit_transform(X_train)
    X_test_scaled_svm = scaler_svm.transform(X_test)

    svm_model.fit(X_train_scaled_svm, y_train)
    svm_accuracy = svm_model.score(X_test_scaled_svm, y_test)
    svm_path = MODELS_DIR / 'svm_best.pkl'
    joblib.dump({'model': svm_model.best_estimator_, 'scaler': scaler_svm}, svm_path)
    print(f"[OK] SVM - Test Accuracy: {svm_accuracy:.2%} (Best params: {svm_model.best_params_})")
    results['svm'] = svm_accuracy

    # 3. XGBoost
    print("\n[3/3] Training XGBoost...")
    xgb_grid = {
        'max_depth': CLASSIFICATION_PARAMS['xgboost']['max_depth'],
        'learning_rate': CLASSIFICATION_PARAMS['xgboost']['learning_rate'],
        'n_estimators': CLASSIFICATION_PARAMS['xgboost']['n_estimators'],
    }
    xgb_base = XGBClassifier(
        eval_metric=CLASSIFICATION_PARAMS['xgboost']['eval_metric'],
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    xgb_model = GridSearchCV(
        xgb_base, xgb_grid, cv=CLASSIFICATION_PARAMS['xgboost']['cv'], n_jobs=-1
    )
    xgb_model.fit(X_train, y_train)
    xgb_accuracy = xgb_model.score(X_test, y_test)
    xgb_path = MODELS_DIR / 'xgboost_best.pkl'
    joblib.dump(xgb_model.best_estimator_, xgb_path)
    print(f"[OK] XGBoost - Test Accuracy: {xgb_accuracy:.2%} (Best params: {xgb_model.best_params_})")
    results['xgboost'] = xgb_accuracy

    return results

def main():
    """Main pipeline."""
    print("\n" + "="*60)
    print("CLASSIFICATION: Predict User's Favorite Genre")
    print("="*60)

    # Load data
    df = load_and_prepare_data()

    # Create features and targets
    X, y, le = create_features_and_targets(df)

    # Train and save all models
    results = train_and_save_models(X, y)

    # Summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    for model_name, accuracy in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"{model_name.upper():<20} Accuracy: {accuracy:.2%}")

    best_model = max(results.items(), key=lambda x: x[1])
    print(f"\nBest model: {best_model[0].upper()} ({best_model[1]:.2%})")
    print("\n[OK] Classification training complete!")

if __name__ == "__main__":
    main()
