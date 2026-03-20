#!/usr/bin/env python
"""Run the API from the project root."""

import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

# Import and run the API
from api import app
import uvicorn

if __name__ == "__main__":
    print("\n" + "="*60)
    print("Movie Recommendation System API")
    print("="*60)
    print("\nInteractive docs: http://localhost:8888/docs")
    print("="*60 + "\n")

    uvicorn.run(app, host="0.0.0.0", port=8888)
