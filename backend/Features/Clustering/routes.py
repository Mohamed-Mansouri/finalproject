"""Clustering API Routes - Can be used standalone or in global API."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
import joblib
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import logging

from core.data_loader import DataLoader
from Features.Clustering.config import ALL_GENRES

logger = logging.getLogger(__name__)

# Create router for this feature
router = APIRouter(
    prefix="/clustering",
    tags=["clustering"],
    responses={404: {"description": "Not found"}},
)

# ==================== Models ====================

class AnalyzeUserClusteringRequest(BaseModel):
    """Analyze user clustering request."""
    user_id: int
    model: str = "kmeans"


class AnalyzeUserClusteringResponse(BaseModel):
    """User clustering response."""
    user_id: int
    cluster: int
    model: str


# ==================== Global State ====================

clust_loaded = {}
data_loader = None


def load_models():
    """Load clustering models."""
    global clust_loaded, data_loader

    if clust_loaded:
        return  # Already loaded

    print("Loading Clustering models...")
    project_root = Path(__file__).parent.parent.parent

    for model_name in ['kmeans', 'dbscan']:
        try:
            clust_path = project_root / 'Features' / 'Clustering' / 'models' / f'{model_name}_best.pkl'
            model_data = joblib.load(str(clust_path))
            clust_loaded[model_name] = model_data
            print(f"[OK] Loaded Clustering - {model_name}")
        except Exception as e:
            print(f"[FAIL] Clustering - {model_name}: {e}")

    # Load data
    try:
        data_loader = DataLoader()
        print("[OK] Loaded data for Clustering")
    except Exception as e:
        print(f"[FAIL] Data loader: {e}")


# ==================== Routes ====================

@router.get("/")
def clustering_info():
    """Get clustering task info."""
    return {
        "task": "clustering",
        "description": "Segment users by genre preferences",
        "models": list(clust_loaded.keys()),
        "features": 22,
        "clusters": "0-4 (KMeans), -1 to 0 (DBSCAN)"
    }


@router.post("/analyze-user", response_model=AnalyzeUserClusteringResponse)
def analyze_user_clustering(request: AnalyzeUserClusteringRequest) -> AnalyzeUserClusteringResponse:
    """Analyze user and assign to cluster."""
    load_models()

    try:
        logger.info(f"Clustering request - User ID: {request.user_id}, Model: {request.model}")

        if not data_loader:
            raise ValueError("Data loader not available")

        # Load data
        df_ratings = data_loader.ratings
        df_movies = data_loader.movies

        # Get user ratings
        user_ratings = df_ratings[df_ratings['userId'] == request.user_id].copy()
        if len(user_ratings) == 0:
            raise ValueError(f"User {request.user_id} not found")

        # Merge with genres
        user_ratings = user_ratings.merge(df_movies[['movieId', 'genres']], on='movieId', how='left')
        user_ratings['genres_list'] = user_ratings['genres'].apply(
            lambda x: x.split('|') if isinstance(x, str) else []
        )

        # Build clustering features (22 features)
        features_list = []

        # Genre preferences (20 genres)
        for genre in ALL_GENRES:
            genre_ratings = user_ratings[user_ratings['genres_list'].apply(lambda g: genre in g)]['rating']
            genre_avg = genre_ratings.mean() if len(genre_ratings) > 0 else 0.0
            features_list.append(genre_avg)

        # User statistics
        user_avg = user_ratings['rating'].mean()
        user_count = len(user_ratings)
        features_list.append(user_avg)
        features_list.append(user_count)

        # Create feature array
        features = np.array(features_list).reshape(1, -1)

        # Get cluster assignment
        if request.model not in clust_loaded:
            raise ValueError(f"Model '{request.model}' not available")

        model_data = clust_loaded[request.model]

        # Handle both dict (with scaler) and direct model formats
        if isinstance(model_data, dict):
            model = model_data['model']
            scaler = model_data.get('scaler')
            if scaler:
                features = scaler.transform(features)
        else:
            model = model_data
            # Try to scale if scaler is available
            try:
                scaler = model_data.get('scaler') if hasattr(model_data, 'get') else None
                if scaler:
                    features = scaler.transform(features)
            except:
                pass

        cluster = model.predict(features)[0]

        logger.info(f"Clustering prediction: cluster={cluster}")

        return AnalyzeUserClusteringResponse(
            user_id=request.user_id,
            cluster=int(cluster),
            model=request.model
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Clustering error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
