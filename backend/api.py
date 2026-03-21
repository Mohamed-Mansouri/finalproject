"""Unified Global API - Combines all feature routes."""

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

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Import all feature routers
from Features.Classification.routes import router as classification_router, load_models as load_clf_models
from Features.Regression.routes import router as regression_router, load_models as load_reg_models
from Features.Clustering.routes import router as clustering_router, load_models as load_clust_models
from Features.Recommendation.routes import router as recommendation_router, load_models as load_rec_models

# Create app
app = FastAPI(
    title="Movie Recommendation System - Unified API",
    description="All ML features in one API: Classification, Regression, Clustering, Recommendation",
    version="2.0.0"
)

# Add CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include all feature routers
print("\n" + "="*60)
print("Loading all feature routers...")
print("="*60)

app.include_router(classification_router)
print("[OK] Included Classification router (/classification)")

app.include_router(regression_router)
print("[OK] Included Regression router (/regression)")

app.include_router(clustering_router)
print("[OK] Included Clustering router (/clustering)")

app.include_router(recommendation_router)
print("[OK] Included Recommendation router (/recommendation)")

# Root endpoint
@app.get("/")
def root():
    """Root endpoint with API overview."""
    return {
        "api": "Movie Recommendation System - Unified Global API",
        "version": "2.0.0",
        "description": "Combined API for all ML features",
        "features": {
            "classification": {
                "endpoint": "GET/POST /classification",
                "description": "Predict user's favorite genre"
            },
            "regression": {
                "endpoint": "GET/POST /regression",
                "description": "Predict movie rating for user"
            },
            "clustering": {
                "endpoint": "GET/POST /clustering",
                "description": "Segment users by preferences"
            },
            "recommendation": {
                "endpoint": "GET/POST /recommendation",
                "description": "Recommend movies to user"
            }
        },
        "docs": "/docs",
        "standalone_apis": {
            "classification": "python Features/Classification/api.py (port 8000)",
            "regression": "python Features/Regression/api.py (port 8001)",
            "clustering": "python Features/Clustering/api.py (port 8002)",
            "recommendation": "python Features/Recommendation/api.py (port 8003)"
        }
    }

@app.get("/status")
def status():
    """Get API status and loaded models."""
    return {
        "status": "OK",
        "features": [
            "classification",
            "regression",
            "clustering",
            "recommendation"
        ],
        "port": 8889,
        "docs": "http://localhost:8889/docs"
    }

# Load all models on startup
@app.on_event("startup")
def startup_event():
    """Load all models on startup."""
    print("\n" + "="*60)
    print("Loading models from all features...")
    print("="*60 + "\n")

    load_clf_models()
    load_reg_models()
    load_clust_models()
    load_rec_models()

    print("\n" + "="*60)
    print("All models loaded successfully!")
    print("="*60)

if __name__ == "__main__":
    print("\n" + "="*60)
    print("UNIFIED GLOBAL API - All Features Combined")
    print("="*60)
    print("Docs: http://localhost:8889/docs")
    print("\nFeature APIs (standalone):")
    print("  - Classification: python Features/Classification/api.py")
    print("  - Regression: python Features/Regression/api.py")
    print("  - Clustering: python Features/Clustering/api.py")
    print("  - Recommendation: python Features/Recommendation/api.py")
    print("="*60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8889)
