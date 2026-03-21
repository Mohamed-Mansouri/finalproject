"""Classification API Routes - Can be used standalone or in global API."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
import joblib
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import logging

from core.data_loader import DataLoader
from Features.Classification.config import ALL_GENRES

logger = logging.getLogger(__name__)

# Create router for this feature
router = APIRouter(
    prefix="/classification",
    tags=["classification"],
    responses={404: {"description": "Not found"}},
)

# ==================== Models ====================

class AnalyzeUserRequest(BaseModel):
    """Analyze user request."""
    user_id: int
    model: str = "xgboost"


class PredictionData(BaseModel):
    """Prediction data."""
    top_genres: List[dict]
    model: str


class UserStats(BaseModel):
    """User statistics."""
    user_id: int
    movie_count: int
    avg_rating: float
    rating_std: float


class AnalyzeUserResponse(BaseModel):
    """User analysis response."""
    prediction: PredictionData
    user_stats: UserStats


# ==================== Global State ====================

clf_loaded = {}
data_loader = None


def load_models():
    """Load classification models."""
    global clf_loaded, data_loader

    if clf_loaded:
        return  # Already loaded

    print("Loading Classification models...")
    project_root = Path(__file__).parent.parent.parent

    for model_name in ['knn', 'svm', 'xgboost']:
        try:
            clf_path = project_root / 'Features' / 'Classification' / 'models' / f'{model_name}_best.pkl'
            model_data = joblib.load(str(clf_path))
            if isinstance(model_data, dict):
                clf_loaded[model_name] = model_data
            else:
                clf_loaded[model_name] = model_data
            print(f"[OK] Loaded Classification - {model_name}")
        except Exception as e:
            print(f"[FAIL] Classification - {model_name}: {e}")

    # Load data
    try:
        data_loader = DataLoader()
        print("[OK] Loaded data for Classification")
    except Exception as e:
        print(f"[FAIL] Data loader: {e}")


# ==================== Routes ====================

@router.get("/")
def classification_info():
    """Get classification task info."""
    return {
        "task": "classification",
        "description": "Predict user's favorite genre",
        "models": list(clf_loaded.keys()),
        "features": 44,
        "classes": 12
    }


@router.post("/analyze-user", response_model=AnalyzeUserResponse)
def analyze_user(request: AnalyzeUserRequest) -> AnalyzeUserResponse:
    """Analyze user and predict favorite genre."""
    load_models()

    try:
        logger.info(f"Classification request - User ID: {request.user_id}, Model: {request.model}")

        if not data_loader:
            raise ValueError("Data loader not available")

        # Load data
        df_ratings = data_loader.ratings
        df_movies = data_loader.movies

        # Get user ratings
        user_ratings = df_ratings[df_ratings['userId'] == request.user_id].copy()
        if len(user_ratings) == 0:
            raise ValueError(f"User {request.user_id} not found")

        # Merge with movie data
        user_ratings = user_ratings.merge(df_movies[['movieId', 'genres']], on='movieId', how='left')
        user_ratings['genres_list'] = user_ratings['genres'].apply(
            lambda x: x.split('|') if isinstance(x, str) else []
        )

        # Build 44 features: 20 genre avgs + 20 genre props + 4 user stats
        features_list = []

        # Genre averages (20)
        for genre in ALL_GENRES:
            genre_ratings = user_ratings[user_ratings['genres_list'].apply(lambda g: genre in g)]['rating']
            genre_avg = genre_ratings.mean() if len(genre_ratings) > 0 else 0.0
            features_list.append(genre_avg)

        # Genre proportions (20)
        total_movies = len(user_ratings)
        for genre in ALL_GENRES:
            genre_count = user_ratings['genres_list'].apply(lambda g: genre in g).sum()
            proportion = genre_count / total_movies if total_movies > 0 else 0.0
            features_list.append(proportion)

        # User statistics (4)
        user_avg_rating = user_ratings['rating'].mean()
        user_movie_count = len(user_ratings)

        # Calculate average movie popularity
        from core.data_loader import DataLoader as DL
        loader = DL()
        movie_counts = loader.ratings['movieId'].value_counts()
        user_movie_popularity = user_ratings['movieId'].map(movie_counts).mean()

        # Calculate user average tag score
        loader_genome = loader.genome_scores if hasattr(loader, 'genome_scores') else None
        if loader_genome is not None:
            user_avg_tag_score = user_ratings['movieId'].map(
                lambda mid: loader_genome[loader_genome['movieId'] == mid]['relevance'].mean()
            ).mean()
        else:
            user_avg_tag_score = 0.0

        features_list.append(user_avg_rating)
        features_list.append(user_movie_count)
        features_list.append(user_movie_popularity)
        features_list.append(user_avg_tag_score)

        features = np.array(features_list).reshape(1, -1)

        # Check feature count
        if features.shape[1] != 44:
            raise ValueError(f"Feature count mismatch: expected 44, got {features.shape[1]}")

        # Get model
        if request.model not in clf_loaded:
            raise ValueError(f"Model '{request.model}' not available")

        model_data = clf_loaded[request.model]

        # Handle dict with scaler
        if isinstance(model_data, dict):
            model = model_data['model']
            scaler = model_data.get('scaler')
            if scaler:
                features = scaler.transform(features)
        else:
            model = model_data

        # Get prediction probabilities
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(features)[0]
            top_indices = np.argsort(proba)[-4:][::-1]
            top_genres = [
                {"genre": ALL_GENRES[idx], "confidence": float(proba[idx])}
                for idx in top_indices
            ]
        else:
            prediction = model.predict(features)[0]
            top_genres = [{"genre": ALL_GENRES[prediction], "confidence": 1.0}]

        logger.info(f"Classification prediction successful")

        # Calculate user stats
        rating_std = user_ratings['rating'].std() if len(user_ratings) > 1 else 0.0

        return AnalyzeUserResponse(
            prediction=PredictionData(
                top_genres=top_genres,
                model=request.model
            ),
            user_stats=UserStats(
                user_id=request.user_id,
                movie_count=len(user_ratings),
                avg_rating=float(user_avg_rating),
                rating_std=float(rating_std)
            )
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Classification error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
