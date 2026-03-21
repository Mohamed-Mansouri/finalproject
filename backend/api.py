"""Unified REST API for all 4 Machine Learning Features."""

import sys
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add project to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import uvicorn
from sklearn.preprocessing import StandardScaler, LabelEncoder

from core.data_loader import DataLoader
from Features.Classification.config import ALL_GENRES as CLASSIFICATION_GENRES
from Features.Regression.config import ALL_GENRES as REGRESSION_GENRES

app = FastAPI(
    title="Movie Recommendation System API",
    description="Unified API for Classification, Regression, Clustering, and Recommendation",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods
    allow_headers=["*"],  # Allow all headers
)

# Load all models from disk
print("Loading all models...")

clf_loaded = {}
reg_loaded = {}
clust_loaded = {}
rec_loaded = {}

# Load Classification (all 3 models: KNN, SVM, XGBoost)
for model_name in ['knn', 'svm', 'xgboost']:
    try:
        clf_path = project_root / 'Features' / 'Classification' / 'models' / f'{model_name}_best.pkl'
        model_data = joblib.load(clf_path)
        # KNN and SVM have scaler; XGBoost doesn't
        if isinstance(model_data, dict):
            clf_loaded[model_name] = model_data
        else:
            clf_loaded[model_name] = model_data
        print(f"[OK] Loaded Classification - {model_name}")
    except Exception as e:
        print(f"[FAIL] Classification - {model_name}: {e}")

# Load Regression (3 models: Ridge, PolyRidge, RandomForest)
for model_name in ['ridge', 'polynomial_ridge', 'random_forest']:
    try:
        reg_path = project_root / 'Features' / 'Regression' / 'models' / f'{model_name}_best.pkl'
        model_data = joblib.load(reg_path)
        reg_loaded[model_name] = model_data
        print(f"[OK] Loaded Regression - {model_name}")
    except Exception as e:
        print(f"[FAIL] Regression - {model_name}: {e}")

# Load Clustering (2 models: KMeans, DBSCAN)
for model_name in ['kmeans', 'dbscan']:
    try:
        clust_path = project_root / 'Features' / 'Clustering' / 'models' / f'{model_name}_best.pkl'
        model_data = joblib.load(clust_path)
        clust_loaded[model_name] = model_data
        print(f"[OK] Loaded Clustering - {model_name}")
    except Exception as e:
        print(f"[FAIL] Clustering - {model_name}: {e}")

# Load Recommendation (hybrid model)
try:
    rec_path = project_root / 'Features' / 'Recommendation' / 'models' / 'hybrid_recommendation_best.pkl'
    rec_loaded['hybrid'] = joblib.load(rec_path)
    print("[OK] Loaded Recommendation - hybrid")
except Exception as e:
    print(f"[FAIL] Recommendation - hybrid: {e}")

# Scalers removed - using models that don't need scaling

print("\n" + "="*60)


# ======================== Request/Response Models ========================

class ClassificationRequest(BaseModel):
    """Classification prediction request."""
    features: List[float]
    model: str = "svm"


class ClassificationResponse(BaseModel):
    """Classification prediction response."""
    task: str = "classification"
    model: str
    prediction: int
    confidence: Optional[float] = None


class RegressionRequest(BaseModel):
    """Regression prediction request."""
    features: List[float]
    model: str = "random_forest"


class RegressionResponse(BaseModel):
    """Regression prediction response."""
    task: str = "regression"
    model: str
    prediction: float


class ClusteringRequest(BaseModel):
    """Clustering assignment request."""
    features: List[float]
    model: str = "kmeans"


class ClusteringResponse(BaseModel):
    """Clustering assignment response."""
    task: str = "clustering"
    model: str
    cluster: int


class RecommendationRequest(BaseModel):
    """Recommendation request."""
    user_id: int
    n_recommendations: int = 5
    model: str = "collaborative"


class RecommendationResponse(BaseModel):
    """Recommendation response."""
    task: str = "recommendation"
    model: str
    user_id: int
    recommendations: List[dict]  # List of {movie_id, title}


# ======================== API Endpoints ========================

@app.get("/")
def root():
    """Health check and API info."""
    return {
        "status": "ok",
        "name": "Movie Recommendation System API",
        "tasks": {
            "classification": list(clf_loaded.keys()),
            "regression": list(reg_loaded.keys()),
            "clustering": list(clust_loaded.keys()),
            "recommendation": list(rec_loaded.keys())
        }
    }


@app.get("/health")
def health():
    """Health check."""
    return {"status": "healthy"}


# ==================== Classification Endpoints ====================

@app.get("/tasks/classification")
def classification_info():
    """Get classification task info."""
    return {
        "task": "classification",
        "description": "Predict user's top genre preference",
        "available_models": list(clf_loaded.keys()),
        "default_model": "xgboost",
        "feature_count": 44
    }


def calculate_user_features(user_id: int, df_ratings: pd.DataFrame, df_movies: pd.DataFrame, df_genome: pd.DataFrame = None):
    """Calculate 44 features for a user from their rating history."""
    # Filter ratings for this user
    user_ratings = df_ratings[df_ratings['userId'] == user_id].copy()

    if len(user_ratings) == 0:
        raise ValueError(f"User {user_id} not found in dataset")

    # Merge with movie genres
    user_data = user_ratings.merge(df_movies[['movieId', 'genres']], on='movieId')

    # Merge with genome scores if available
    if df_genome is not None:
        df_genome_agg = df_genome.groupby('movieId')['relevance'].mean().reset_index()
        df_genome_agg.rename(columns={'relevance': 'avg_tag_score'}, inplace=True)
        user_data = user_data.merge(df_genome_agg, on='movieId', how='left')
        user_data['avg_tag_score'].fillna(0, inplace=True)
    else:
        user_data['avg_tag_score'] = 0.0

    # Parse genres
    user_data['genres_list'] = user_data['genres'].apply(
        lambda x: x.split('|') if isinstance(x, str) else []
    )

    # Calculate movie popularity (number of ratings per movie)
    movie_counts = df_ratings.groupby('movieId').size().reset_index(name='movie_popularity')
    user_data = user_data.merge(movie_counts, on='movieId', how='left')

    features = []

    # Calculate features for each genre (40 features: 20 genres × 2)
    for genre in CLASSIFICATION_GENRES:
        # Average rating for this genre
        genre_ratings = user_data[user_data['genres_list'].apply(lambda g: genre in g)]['rating']
        avg_rating = genre_ratings.mean() if len(genre_ratings) > 0 else 0.0
        features.append(avg_rating)

        # Proportion of ratings in this genre
        genre_count = len(genre_ratings)
        proportion = genre_count / len(user_data) if len(user_data) > 0 else 0.0
        features.append(proportion)

    # User statistics
    user_avg_rating = user_data['rating'].mean()
    user_movie_count = len(user_data)

    # Feature 41: User average rating
    features.append(user_avg_rating)

    # Feature 42: User count of ratings
    features.append(user_movie_count)

    # Feature 43: Average popularity of rated movies
    avg_popularity = user_data['movie_popularity'].mean()
    features.append(avg_popularity)

    # Feature 44: User average tag score
    user_avg_tag_score = user_data['avg_tag_score'].mean()
    features.append(user_avg_tag_score)

    return np.array(features), {
        'user_id': user_id,
        'movie_count': user_movie_count,
        'avg_rating': user_avg_rating,
        'rating_std': user_data['rating'].std() if len(user_data) > 1 else 0.0
    }


@app.post("/classify", response_model=ClassificationResponse)
def classify(request: ClassificationRequest) -> ClassificationResponse:
    """Predict genre classification."""
    if request.model not in clf_loaded:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{request.model}' not available. Use: {list(clf_loaded.keys())}"
        )

    if len(request.features) != 44:
        raise HTTPException(status_code=400, detail=f"Expected 44 features, got {len(request.features)}")

    try:
        X = np.array(request.features).reshape(1, -1)
        model = clf_loaded[request.model]
        prediction = model.predict(X)[0]

        confidence = None
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)[0]
            confidence = float(np.max(proba))

        return ClassificationResponse(
            model=request.model,
            prediction=int(prediction),
            confidence=confidence
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class UserAnalysisRequest(BaseModel):
    """User analysis request."""
    user_id: int
    model: str = "svm"


@app.post("/analyze-user")
def analyze_user(request: UserAnalysisRequest) -> dict:
    """Analyze real user and predict top favorite genres."""
    try:
        logger.info(f"Classification request - User ID: {request.user_id}, Model: {request.model}")

        # Load data
        loader = DataLoader()
        df_ratings = loader.ratings
        df_movies = loader.movies
        df_genome = loader.genome_scores

        # Calculate features for user
        features, user_stats = calculate_user_features(request.user_id, df_ratings, df_movies, df_genome)

        # Make prediction
        if request.model not in clf_loaded:
            raise ValueError(f"Model '{request.model}' not available")

        model_path = Path(project_root) / 'Features' / 'Classification' / 'models' / f'{request.model}_best.pkl'
        logger.info(f"Using model: {model_path}")

        model_data = clf_loaded[request.model]

        # Handle both dict (with scaler) and direct model formats
        features_for_pred = features.reshape(1, -1)
        if isinstance(model_data, dict):
            model = model_data['model']
            scaler = model_data.get('scaler')
            if scaler:
                features_for_pred = scaler.transform(features_for_pred)
        else:
            model = model_data

        # Get top 4 genre predictions with probabilities
        top_genres = []
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(features_for_pred)[0]
            # Get top 4 genre indices sorted by confidence
            top_indices = np.argsort(proba)[-4:][::-1]

            from Features.Classification.config import ALL_GENRES
            for idx in top_indices:
                if idx < len(ALL_GENRES):
                    top_genres.append({
                        "genre": ALL_GENRES[idx],
                        "confidence": float(proba[idx])
                    })
        else:
            # If model doesn't support probabilities, just return the single prediction
            prediction = model.predict(features_for_pred)[0]
            from Features.Classification.config import ALL_GENRES
            if prediction < len(ALL_GENRES):
                top_genres.append({
                    "genre": ALL_GENRES[prediction],
                    "confidence": None
                })

        return {
            "prediction": {
                "model": request.model,
                "top_genres": top_genres
            },
            "user_stats": user_stats
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Regression Endpoints ====================

@app.get("/tasks/regression")
def regression_info():
    """Get regression task info."""
    return {
        "task": "regression",
        "description": "Predict movie ratings",
        "available_models": list(reg_loaded.keys()),
        "default_model": "random_forest",
        "feature_count": "Variable"
    }


@app.post("/predict-rating", response_model=RegressionResponse)
def predict_rating(request: RegressionRequest) -> RegressionResponse:
    """Predict movie rating with raw features."""
    if request.model not in reg_loaded:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{request.model}' not available. Use: {list(reg_loaded.keys())}"
        )

    try:
        X = np.array(request.features).reshape(1, -1)
        model = reg_loaded[request.model]
        prediction = model.predict(X)[0]

        return RegressionResponse(
            model=request.model,
            prediction=float(prediction)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class UserMovieRatingRequest(BaseModel):
    """Predict rating for user-movie pair."""
    user_id: int
    movie_id: int
    model: str = "random_forest"


@app.post("/predict-rating-user-movie")
def predict_user_movie_rating(request: UserMovieRatingRequest) -> dict:
    """Predict rating for a specific user-movie pair."""
    try:
        logger.info(f"Regression request - User ID: {request.user_id}, Movie ID: {request.movie_id}, Model: {request.model}")

        # Load data
        loader = DataLoader()
        df_ratings = loader.ratings
        df_movies = loader.movies

        # Get user ratings
        user_ratings = df_ratings[df_ratings['userId'] == request.user_id].copy()
        if len(user_ratings) == 0:
            raise ValueError(f"User {request.user_id} not found")

        # Get movie info
        movie_info = df_movies[df_movies['movieId'] == request.movie_id]
        if len(movie_info) == 0:
            raise ValueError(f"Movie {request.movie_id} not found")

        # Merge with movie genres
        user_ratings = user_ratings.merge(df_movies[['movieId', 'genres']], on='movieId', how='left')
        user_ratings['genres_list'] = user_ratings['genres'].apply(
            lambda x: x.split('|') if isinstance(x, str) else []
        )

        # Get movie genres
        movie_genres = movie_info.iloc[0]['genres']
        movie_genres_list = movie_genres.split('|') if isinstance(movie_genres, str) else []

        # Calculate user statistics
        user_avg = user_ratings['rating'].mean()
        user_std = user_ratings['rating'].std() if len(user_ratings) > 1 else 0.0
        user_min = user_ratings['rating'].min()
        user_max = user_ratings['rating'].max()
        user_count = len(user_ratings)

        # Calculate movie statistics
        movie_ratings = df_ratings[df_ratings['movieId'] == request.movie_id]
        movie_avg = movie_ratings['rating'].mean() if len(movie_ratings) > 0 else 0.0
        movie_std = movie_ratings['rating'].std() if len(movie_ratings) > 1 else 0.0
        movie_min = movie_ratings['rating'].min() if len(movie_ratings) > 0 else 0.0
        movie_max = movie_ratings['rating'].max() if len(movie_ratings) > 0 else 0.0
        movie_count = len(movie_ratings)

        # Calculate global mean for bias
        global_mean = df_ratings['rating'].mean()

        # Bias features
        user_bias = user_avg - global_mean
        movie_bias = movie_avg - global_mean
        user_movie_bias = user_bias + movie_bias

        # Popularity features
        max_count = df_ratings.groupby('movieId').size().max()
        movie_popularity = movie_count / max_count if max_count > 0 else 0.0
        log_movie_popularity = np.log1p(movie_count)

        # Activity features
        log_user_activity = np.log1p(user_count)
        activity_popularity_ratio = user_count / (movie_count + 1)

        # Cross feature
        user_movie_interaction = user_avg * movie_avg

        # Build feature vector (37 features total)
        features_list = [
            user_avg, user_std, user_min, user_max, user_count,  # 5 user stats
            movie_avg, movie_std, movie_min, movie_max, movie_count,  # 5 movie stats
            user_bias, movie_bias, user_movie_bias,  # 3 biases
            movie_popularity, log_movie_popularity,  # 2 popularity
            log_user_activity,  # 1 activity
            user_movie_interaction,  # 1 interaction
        ]

        # Add genre dummies (20 genres)
        for genre in REGRESSION_GENRES:
            features_list.append(1 if genre in movie_genres_list else 0)

        # Create feature array
        features = np.array(features_list).reshape(1, -1)

        # Predict
        if request.model not in reg_loaded:
            raise ValueError(f"Model '{request.model}' not available")

        model_path = Path(project_root) / 'Features' / 'Regression' / 'models' / f'{request.model}_best.pkl'
        logger.info(f"Using model: {model_path}")

        model_data = reg_loaded[request.model]

        # Handle both dict (with scaler) and direct model formats
        features_for_pred = features
        if isinstance(model_data, dict):
            model = model_data['model']
            scaler = model_data.get('scaler')
            if scaler:
                features_for_pred = scaler.transform(features)
        else:
            model = model_data

        prediction = model.predict(features_for_pred)[0]

        # Clamp to valid rating range
        prediction = max(0.0, min(5.0, float(prediction)))

        # Calculate movie average rating
        movie_ratings = df_ratings[df_ratings['movieId'] == request.movie_id]
        movie_avg = movie_ratings['rating'].mean() if len(movie_ratings) > 0 else 3.0

        return {
            "model": request.model,
            "user_id": request.user_id,
            "movie_id": request.movie_id,
            "predicted_rating": prediction,
            "user_avg_rating": float(user_avg),
            "movie_avg_rating": float(movie_avg)
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Clustering Endpoints ====================

@app.get("/tasks/clustering")
def clustering_info():
    """Get clustering task info."""
    return {
        "task": "clustering",
        "description": "User segmentation by genre preferences",
        "available_models": list(clust_loaded.keys()),
        "default_model": "kmeans",
        "feature_count": "Variable"
    }


@app.post("/cluster", response_model=ClusteringResponse)
def cluster(request: ClusteringRequest) -> ClusteringResponse:
    """Assign user to cluster."""
    if request.model not in clust_loaded:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{request.model}' not available. Use: {list(clust_loaded.keys())}"
        )

    try:
        X = np.array(request.features).reshape(1, -1)
        model = clust_loaded[request.model]
        cluster = model.predict(X)[0]

        return ClusteringResponse(
            model=request.model,
            cluster=int(cluster)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class ClusteringAnalysisRequest(BaseModel):
    """Analyze user and assign to cluster."""
    user_id: int
    model: str = "kmeans"


@app.post("/analyze-user-clustering")
def analyze_user_clustering(request: ClusteringAnalysisRequest) -> dict:
    """Analyze user and assign to cluster."""
    try:
        logger.info(f"Clustering request - User ID: {request.user_id}, Model: {request.model}")

        # Load data
        loader = DataLoader()
        df_ratings = loader.ratings
        df_movies = loader.movies

        # Get user ratings
        user_ratings = df_ratings[df_ratings['userId'] == request.user_id].copy()
        if len(user_ratings) == 0:
            raise ValueError(f"User {request.user_id} not found")

        # Merge with genres
        user_ratings = user_ratings.merge(df_movies[['movieId', 'genres']], on='movieId', how='left')
        user_ratings['genres_list'] = user_ratings['genres'].apply(
            lambda x: x.split('|') if isinstance(x, str) else []
        )

        # Build clustering features (22-23 features per clustering config)
        features_list = []

        # Genre preferences (20 genres)
        for genre in CLASSIFICATION_GENRES:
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

        model_path = Path(project_root) / 'Features' / 'Clustering' / 'models' / f'{request.model}_best.pkl'
        logger.info(f"Using model: {model_path}")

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

        return {
            "model": request.model,
            "user_id": request.user_id,
            "cluster": int(cluster)
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Recommendation Endpoints ====================

@app.get("/tasks/recommendation")
def recommendation_info():
    """Get recommendation task info."""
    return {
        "task": "recommendation",
        "description": "Hybrid recommendation system (collaborative + content-based)",
        "available_models": list(rec_loaded.keys()),
        "default_model": "collaborative"
    }


@app.post("/recommend", response_model=RecommendationResponse)
def get_recommendations(request: RecommendationRequest) -> RecommendationResponse:
    """Get movie recommendations for user using hybrid model."""
    # For now, only hybrid model is available
    if "hybrid" not in rec_loaded:
        raise HTTPException(
            status_code=400,
            detail="Recommendation model not available"
        )

    try:
        logger.info(f"Recommendation request - User ID: {request.user_id}, N: {request.n_recommendations}")

        loader = DataLoader()
        df_ratings = loader.ratings
        df_movies = loader.movies

        # Get user's rated movies
        user_ratings = df_ratings[df_ratings['userId'] == request.user_id]
        if len(user_ratings) == 0:
            raise ValueError(f"User {request.user_id} not found in dataset")

        # Load hybrid model
        hybrid_model = rec_loaded['hybrid']
        knn = hybrid_model['knn']
        hybrid_matrix = hybrid_model['hybrid_matrix']
        movie_ids = hybrid_model['movie_ids']

        # Find user's highest rated movie to use as query point
        highest_rated = user_ratings.loc[user_ratings['rating'].idxmax()]
        query_movie_id = highest_rated['movieId']

        # Find movie index in the hybrid matrix
        if query_movie_id not in movie_ids:
            # If exact movie not in model, find closest movie user rated
            for movie_id in user_ratings['movieId']:
                if movie_id in movie_ids:
                    query_movie_id = movie_id
                    break
            else:
                raise ValueError(f"User {request.user_id} has no rated movies in training data")

        # Get movie index in hybrid matrix
        movie_idx = int(np.where(movie_ids == query_movie_id)[0][0])

        # Get the query vector from hybrid matrix
        query_vector = hybrid_matrix[movie_idx:movie_idx+1]

        # Find nearest neighbors (recommendations)
        # n_neighbors includes the query movie itself, so add 1
        distances, indices = knn.kneighbors(query_vector, n_neighbors=request.n_recommendations + 1)

        # Filter out the query movie and get recommended movie IDs
        rec_indices = [idx for idx in indices[0] if idx != movie_idx][:request.n_recommendations]
        rec_movie_ids = [movie_ids[idx] for idx in rec_indices]

        # Get movie titles
        movie_dict = dict(zip(df_movies['movieId'], df_movies['title']))

        recommendations_with_titles = [
            {
                "movie_id": int(movie_id),
                "title": movie_dict.get(int(movie_id), f"Movie {movie_id}")
            }
            for movie_id in rec_movie_ids
        ]

        return RecommendationResponse(
            model="hybrid",
            user_id=request.user_id,
            recommendations=recommendations_with_titles
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Recommendation error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Batch/Multi-task Endpoints ====================

@app.post("/analyze")
def analyze_user(data: dict):
    """Comprehensive analysis using all 4 tasks."""
    try:
        results = {}

        # Classification
        if "classification_features" in data and clf_loaded:
            clf_req = ClassificationRequest(
                features=data["classification_features"],
                model=data.get("classification_model", "svm")
            )
            results["classification"] = classify(clf_req).dict()

        # Regression
        if "regression_features" in data and reg_loaded:
            reg_req = RegressionRequest(
                features=data["regression_features"],
                model=data.get("regression_model", "random_forest")
            )
            results["regression"] = predict_rating(reg_req).dict()

        # Clustering
        if "clustering_features" in data and clust_loaded:
            clust_req = ClusteringRequest(
                features=data["clustering_features"],
                model=data.get("clustering_model", "kmeans")
            )
            results["clustering"] = cluster(clust_req).dict()

        # Recommendation
        if "user_id" in data and rec_loaded:
            rec_req = RecommendationRequest(
                user_id=data["user_id"],
                n_recommendations=data.get("n_recommendations", 5),
                model=data.get("recommendation_model", "collaborative")
            )
            results["recommendation"] = get_recommendations(rec_req).dict()

        return results

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/docs")
def api_docs():
    """API documentation."""
    return {
        "title": "Movie Recommendation System API",
        "version": "1.0.0",
        "tasks": {
            "classification": {
                "endpoint": "POST /classify",
                "description": "Predict user's genre preference",
                "docs": "GET /tasks/classification"
            },
            "regression": {
                "endpoint": "POST /predict-rating",
                "description": "Predict movie rating",
                "docs": "GET /tasks/regression"
            },
            "clustering": {
                "endpoint": "POST /cluster",
                "description": "Segment user by preferences",
                "docs": "GET /tasks/clustering"
            },
            "recommendation": {
                "endpoint": "POST /recommend",
                "description": "Get movie recommendations",
                "docs": "GET /tasks/recommendation"
            }
        },
        "full_documentation": "Visit /docs for interactive API documentation"
    }


if __name__ == "__main__":
    print("Starting Unified API Server...")
    print("Interactive docs: http://localhost:8000/docs")
    print("="*60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8888)
