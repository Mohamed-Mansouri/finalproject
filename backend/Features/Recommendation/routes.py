"""Recommendation API Routes - Can be used standalone or in global API."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
import joblib
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import logging

from core.data_loader import DataLoader

logger = logging.getLogger(__name__)

# Create router for this feature
router = APIRouter(
    prefix="/recommendation",
    tags=["recommendation"],
    responses={404: {"description": "Not found"}},
)

# ==================== Models ====================

class RecommendationRequest(BaseModel):
    """Recommendation request."""
    user_id: int
    n_recommendations: int = 5
    model: str = "hybrid"


class MovieRecommendation(BaseModel):
    """Single movie recommendation."""
    movie_id: int
    title: str
    similarity_score: Optional[float] = None


class RecommendationResponse(BaseModel):
    """Recommendation response."""
    user_id: int
    recommendations: List[MovieRecommendation]
    model: str


# ==================== Global State ====================

rec_loaded = {}
data_loader = None


def load_models():
    """Load recommendation models."""
    global rec_loaded, data_loader

    if rec_loaded:
        return  # Already loaded

    print("Loading Recommendation models...")
    project_root = Path(__file__).parent.parent.parent

    try:
        rec_path = project_root / 'Features' / 'Recommendation' / 'models' / 'hybrid_recommendation_best.pkl'
        rec_loaded['hybrid'] = joblib.load(str(rec_path))
        print("[OK] Loaded Recommendation - hybrid")
    except Exception as e:
        print(f"[FAIL] Recommendation - hybrid: {e}")

    # Load data
    try:
        data_loader = DataLoader()
        print("[OK] Loaded data for Recommendation")
    except Exception as e:
        print(f"[FAIL] Data loader: {e}")


# ==================== Routes ====================

@router.get("/")
def recommendation_info():
    """Get recommendation task info."""
    return {
        "task": "recommendation",
        "description": "Recommend similar movies to user",
        "models": list(rec_loaded.keys()),
        "approach": "Hybrid (45% Collaborative + 55% Content-Based)",
        "features": 57
    }


@router.post("/recommend", response_model=RecommendationResponse)
def recommend(request: RecommendationRequest) -> RecommendationResponse:
    """Get movie recommendations for user."""
    load_models()

    try:
        logger.info(f"Recommendation request - User: {request.user_id}, N: {request.n_recommendations}")

        if not data_loader:
            raise ValueError("Data loader not available")

        if request.model not in rec_loaded:
            raise ValueError(f"Model '{request.model}' not available")

        # Load model
        model_package = rec_loaded[request.model]
        knn = model_package['knn']
        hybrid_matrix = model_package['hybrid_matrix']
        movie_ids = model_package['movie_ids']

        df_ratings = data_loader.ratings
        df_movies = data_loader.movies

        # Get user's highest-rated movie
        user_ratings = df_ratings[df_ratings['userId'] == request.user_id]
        if len(user_ratings) == 0:
            raise ValueError(f"User {request.user_id} not found")

        highest_rated = user_ratings.loc[user_ratings['rating'].idxmax()]
        query_movie_id = highest_rated['movieId']

        # Find query movie in hybrid matrix
        query_idx = np.where(movie_ids == query_movie_id)[0]
        if len(query_idx) == 0:
            raise ValueError(f"Movie {query_movie_id} not found in recommendation model")

        query_idx = query_idx[0]
        query_vector = hybrid_matrix[query_idx:query_idx + 1]

        # Get nearest neighbors
        distances, indices = knn.kneighbors(query_vector, n_neighbors=request.n_recommendations + 1)

        # Filter out query movie and get top N
        rec_data = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx != query_idx:
                rec_data.append((idx, distance))
                if len(rec_data) >= request.n_recommendations:
                    break

        rec_indices = [idx for idx, _ in rec_data]
        rec_distances = [distance for _, distance in rec_data]
        rec_movie_ids = [movie_ids[idx] for idx in rec_indices]

        # Convert distances to similarity scores (1 / (1 + distance))
        similarity_scores = [1.0 / (1.0 + distance) for distance in rec_distances]

        # Get movie titles
        movie_dict = dict(zip(df_movies['movieId'], df_movies['title']))
        recommendations = [
            MovieRecommendation(
                movie_id=int(mid),
                title=movie_dict.get(int(mid), f"Movie {mid}"),
                similarity_score=float(score)
            )
            for mid, score in zip(rec_movie_ids, similarity_scores)
        ]

        logger.info(f"Recommendation successful: {len(recommendations)} movies")

        return RecommendationResponse(
            user_id=request.user_id,
            recommendations=recommendations,
            model=request.model
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Recommendation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
