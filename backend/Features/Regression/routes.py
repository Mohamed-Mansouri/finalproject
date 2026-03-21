"""Regression API Routes - Can be used standalone or in global API."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
import joblib
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
import logging

from core.data_loader import DataLoader
from Features.Regression.config import ALL_GENRES

logger = logging.getLogger(__name__)

# Create router for this feature
router = APIRouter(
    prefix="/regression",
    tags=["regression"],
    responses={404: {"description": "Not found"}},
)

# ==================== Models ====================

class PredictRatingRequest(BaseModel):
    """Rating prediction request."""
    user_id: int
    movie_id: int
    model: str = "random_forest"


class PredictRatingResponse(BaseModel):
    """Rating prediction response."""
    user_id: int
    movie_id: int
    predicted_rating: float
    user_avg_rating: Optional[float] = None
    movie_avg_rating: Optional[float] = None
    model: str


# ==================== Global State ====================

reg_loaded = {}
data_loader = None


def load_models():
    """Load regression models."""
    global reg_loaded, data_loader

    if reg_loaded:
        return  # Already loaded

    print("Loading Regression models...")
    project_root = Path(__file__).parent.parent.parent

    for model_name in ['ridge', 'polynomial_ridge', 'random_forest']:
        try:
            reg_path = project_root / 'Features' / 'Regression' / 'models' / f'{model_name}_best.pkl'
            model_data = joblib.load(str(reg_path))
            reg_loaded[model_name] = model_data
            print(f"[OK] Loaded Regression - {model_name}")
        except Exception as e:
            print(f"[FAIL] Regression - {model_name}: {e}")

    # Load data
    try:
        data_loader = DataLoader()
        print("[OK] Loaded data for Regression")
    except Exception as e:
        print(f"[FAIL] Data loader: {e}")


# ==================== Routes ====================

@router.get("/")
def regression_info():
    """Get regression task info."""
    return {
        "task": "regression",
        "description": "Predict movie rating (0-5 stars)",
        "models": list(reg_loaded.keys()),
        "features": 37,
        "target_range": [0.5, 5.0]
    }


@router.post("/predict-rating", response_model=PredictRatingResponse)
def predict_rating(request: PredictRatingRequest) -> PredictRatingResponse:
    """Predict rating for user-movie pair."""
    load_models()

    try:
        logger.info(f"Regression request - User: {request.user_id}, Movie: {request.movie_id}, Model: {request.model}")

        if not data_loader:
            raise ValueError("Data loader not available")

        df_ratings = data_loader.ratings
        df_movies = data_loader.movies

        # Get user ratings
        user_ratings = df_ratings[df_ratings['userId'] == request.user_id]
        if len(user_ratings) == 0:
            raise ValueError(f"User {request.user_id} not found")

        # Get movie info
        movie_info = df_movies[df_movies['movieId'] == request.movie_id]
        if len(movie_info) == 0:
            raise ValueError(f"Movie {request.movie_id} not found")

        # Extract 37 features
        features_list = []

        # User stats (5)
        user_avg = user_ratings['rating'].mean()
        user_std = user_ratings['rating'].std() if len(user_ratings) > 1 else 0.0
        user_min = user_ratings['rating'].min()
        user_max = user_ratings['rating'].max()
        user_count = len(user_ratings)
        features_list.extend([user_avg, user_std, user_min, user_max, user_count])

        # Movie stats (5)
        movie_ratings = df_ratings[df_ratings['movieId'] == request.movie_id]['rating']
        movie_avg = movie_ratings.mean()
        movie_std = movie_ratings.std() if len(movie_ratings) > 1 else 0.0
        movie_min = movie_ratings.min() if len(movie_ratings) > 0 else 0.0
        movie_max = movie_ratings.max() if len(movie_ratings) > 0 else 0.0
        movie_count = len(movie_ratings)
        features_list.extend([movie_avg, movie_std, movie_min, movie_max, movie_count])

        # Bias features (3)
        global_mean = df_ratings['rating'].mean()
        user_bias = user_avg - global_mean
        movie_bias = movie_avg - global_mean
        user_movie_bias = user_bias + movie_bias
        features_list.extend([user_bias, movie_bias, user_movie_bias])

        # Popularity (2)
        max_count = df_ratings['movieId'].value_counts().max()
        movie_popularity = movie_count / max_count if max_count > 0 else 0.0
        log_movie_popularity = np.log1p(movie_count)
        features_list.extend([movie_popularity, log_movie_popularity])

        # Activity (1)
        log_user_activity = np.log1p(user_count)
        features_list.append(log_user_activity)

        # Interaction (1)
        user_movie_interaction = user_avg * movie_avg
        features_list.append(user_movie_interaction)

        # Genre dummies (20)
        genres = movie_info.iloc[0]['genres'].split('|') if isinstance(movie_info.iloc[0]['genres'], str) else []
        for genre in ALL_GENRES:
            features_list.append(1 if genre in genres else 0)

        features = np.array(features_list).reshape(1, -1)

        # Check feature count
        if features.shape[1] != 37:
            raise ValueError(f"Feature count mismatch: expected 37, got {features.shape[1]}")

        # Get model
        if request.model not in reg_loaded:
            raise ValueError(f"Model '{request.model}' not available")

        model_data = reg_loaded[request.model]

        # Handle dict with scaler
        if isinstance(model_data, dict):
            model = model_data['model']
            scaler = model_data.get('scaler')
            if scaler:
                features = scaler.transform(features)
        else:
            model = model_data

        # Predict
        prediction = model.predict(features)[0]
        prediction = max(0.5, min(5.0, prediction))  # Clamp to valid range

        logger.info(f"Regression prediction: {prediction}")

        return PredictRatingResponse(
            user_id=request.user_id,
            movie_id=request.movie_id,
            predicted_rating=float(prediction),
            user_avg_rating=float(user_avg),
            movie_avg_rating=float(movie_avg),
            model=request.model
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Regression error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
