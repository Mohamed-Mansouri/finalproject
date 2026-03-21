"""Regression API - Standalone version."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

from Features.Regression.routes import router, load_models

# Create app
app = FastAPI(
    title="Regression API",
    description="Predict movie ratings",
    version="1.0.0"
)

# Add CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include router
app.include_router(router)

# Load models on startup
@app.on_event("startup")
def startup_event():
    """Load models on startup."""
    load_models()

@app.get("/")
def root():
    """Root endpoint."""
    return {
        "api": "Regression",
        "docs": "/docs",
        "routes": {
            "GET /regression": "Task info",
            "POST /regression/predict-rating": "Predict rating"
        }
    }

if __name__ == "__main__":
    print("\n" + "="*60)
    print("REGRESSION API - Standalone")
    print("="*60)
    print("Docs: http://localhost:8001/docs\n")
    uvicorn.run(app, host="0.0.0.0", port=8001)
