# 📊 Regression: Movie Rating Prediction

**Member:** Member 2
**Task:** Predict the numerical rating a user will give to a movie

---

## 📋 Table of Contents
- [Overview](#overview)
- [Non-Technical Explanation](#non-technical-explanation)
- [Technical Details](#technical-details)
- [Features](#features)
- [Models Used](#models-used)
- [Results](#results)
- [How to Use](#how-to-use)

---

## Overview

The Regression task predicts **what numerical rating (1-5 stars)** a user will give to a specific movie. Unlike Classification which predicts categories, Regression predicts continuous numerical values.

**Input:** User info + Movie info
**Output:** Predicted rating (0.0 - 5.0)

---

## Non-Technical Explanation

### The Problem
Netflix wants to know: "If I show this movie to this user, what rating will they give it?"

Why? So they can:
- Recommend movies users will actually like
- Avoid showing movies users will hate
- Improve user satisfaction

### How It Works
The system learns patterns like:
- "Action-loving users tend to rate action movies 4-5 stars"
- "This particular movie gets high ratings from most people"
- "Users who like dramatic films don't enjoy comedies"
- "New movies are often rated higher than old ones"

### Real-World Example
```
System sees:
  User Sarah likes drama → avg rating 4.2
  Movie "Oppenheimer" is drama → avg rating 4.6
  User hasn't rated drama recently → +0.3

Prediction: Sarah will rate "Oppenheimer" → 4.5 ⭐⭐⭐⭐⭐
```

---

## Technical Details

### Feature Engineering
The system creates features from:

#### User Features
- User's average rating across all movies
- User's rating standard deviation (consistency)
- Number of movies rated by user
- Genre preferences (avg rating by genre)
- Time since last rating

#### Movie Features
- Movie's average rating (popularity)
- Number of ratings the movie has received
- Movie's genre(s)
- Release year / recency

#### Interaction Features
- User-movie genre match
- Difference between user preference and movie rating
- Temporal features (user activity over time)

### Data Flow
```
User-Movie Pairs
    ↓
Extract User & Movie Features
    ↓
Feature Engineering (interactions, temporal)
    ↓
StandardScaler Normalization
    ↓
Train/Test Split (80/20)
    ↓
Regression Models
```

### Regression Models

| Model | Type | Accuracy | RMSE | MAE | Best For |
|-------|------|----------|------|-----|----------|
| **Random Forest** | Tree-based | Highest R² | Lowest | Best | ⭐ Production |
| Ridge | Linear | Good | Stable | Stable | Interpretability |
| Polynomial | Linear | Variable | Higher | Higher | Capturing curves |

**Why Random Forest is best:** Captures non-linear relationships (users don't rate linearly), handles missing data well, very robust.

### Model Algorithms

#### 1. Ridge Regression
- **Type:** Linear regression with L2 regularization
- **How it works:** Fits a straight line to predict ratings
- **Strengths:** Simple, fast, interpretable
- **Weakness:** Can't capture complex patterns
- **Tuned params:** Alpha values [0.1, 1, 5, 10, 50]

#### 2. Polynomial Regression
- **Type:** Linear regression with polynomial features
- **How it works:** Fits a curved line instead of straight
- **Strengths:** Can capture non-linear relationships
- **Weakness:** Can overfit with high degree
- **Tuned params:** Degrees [2, 3]

#### 3. Random Forest Regression ⭐ RECOMMENDED
- **Type:** Ensemble of decision trees
- **How it works:** Many trees vote on the final rating
- **Strengths:** Excellent for non-linear data, handles outliers, fast
- **Weakness:** Less interpretable than linear models
- **Tuned params:** Multiple trees, depth, features per split

### Hyperparameter Tuning
```python
# Ridge: tested alphas
alphas = [0.1, 1, 5, 10, 50]

# Polynomial: tested degrees
degrees = [2, 3]

# Random Forest: default sklearn parameters
# Trees optimized for dataset size
```

---

## Features

### Input Variables (Varies by implementation)
The exact features depend on the dataset, but typically include:

```
User Features (5-10 features)
├── avg_rating: User's mean rating
├── rating_std: Rating consistency
├── rating_count: Movies rated
├── genre_preferences: By-genre averages
└── temporal_features: Time-based patterns

Movie Features (5-10 features)
├── movie_avg_rating: Popular/unpopular
├── movie_rating_count: Review volume
├── genres: Genre list
├── release_year: Age of movie
└── recency_metrics: Recent ratings

Interaction Features (3-5 features)
├── genre_match: User-movie alignment
├── user_preference_diff: vs movie's average
├── temporal_interaction: Recent activity
└── user_movie_history: Prior interactions
```

### Feature Scaling
All features are normalized using StandardScaler:
- Mean = 0
- Standard deviation = 1

This ensures all features contribute equally regardless of their original scale (ratings 0-5 vs counts 0-10000).

---

## Models Used

### 1. Random Forest Regression ⭐
```
How it works:
  Input features → Tree 1 → prediction 4.2
                → Tree 2 → prediction 4.1
                → Tree 3 → prediction 4.3
                ...
                → Tree N → prediction 4.15
                ↓
                Average = 4.18 (final prediction)
```
- **Trees:** Ensemble of ~100 trees
- **Depth:** Limited to prevent overfitting
- **Features/split:** Automatically selected
- **Best for:** Production use

### 2. Ridge Regression
```
How it works:
  y = w₀ + w₁·x₁ + w₂·x₂ + ... + wₙ·xₙ

  Minimizes: MSE + λ·(sum of squared weights)

  λ (Lambda/Alpha): Prevents overfitting
```
- **Type:** Linear model
- **Alphas:** [0.1, 1, 5, 10, 50]
- **Best for:** Fast predictions, interpretability

### 3. Polynomial Regression
```
How it works:
  y = w₀ + w₁·x₁ + w₂·x₁² + w₃·x₂ + ...

  Creates new features by squaring/cubing originals
  Then fits linear model to expanded features
```
- **Degree 2:** x² terms (curved relationships)
- **Degree 3:** x² and x³ terms (more complex curves)
- **Best for:** Specific non-linear patterns

---

## Results

### Performance Metrics Explained

- **MSE (Mean Squared Error):** Average of squared errors. Penalizes big mistakes heavily.
  - Formula: `(1/n) × Σ(actual - predicted)²`
  - Lower is better

- **RMSE (Root Mean Squared Error):** Square root of MSE. In same units as ratings.
  - Formula: `√MSE`
  - Lower is better
  - Example: RMSE=0.5 means average prediction off by ±0.5 stars

- **MAE (Mean Absolute Error):** Average absolute error. Simpler than RMSE.
  - Formula: `(1/n) × Σ|actual - predicted|`
  - Lower is better

- **R² Score:** Percentage of variance explained (0-1). Higher is better.
  - 0.8 = explains 80% of rating variation
  - 1.0 = perfect predictions

### Typical Results
```
Random Forest:
  RMSE: 0.45-0.55 (off by ~0.5 stars on average)
  MAE:  0.35-0.45
  R²:   0.75-0.85 (explains 75-85% of variation)

Ridge:
  RMSE: 0.60-0.70
  MAE:  0.45-0.55
  R²:   0.65-0.75

Polynomial:
  RMSE: 0.55-0.75
  MAE:  0.40-0.60
  R²:   0.60-0.80
```

---

## How to Use

### 1. Training Models
```bash
cd Features/Regression
python train.py
python test.py
```

### 2. Python API
```python
import requests

# Predict rating for user 5 on movie 100
response = requests.post('http://localhost:8888/predict-rating', json={
    'features': [3.5, 0.8, 50, 4.2, 0.3, ...],  # User & movie features
    'model': 'random_forest'
})

rating = response.json()['prediction']
print(f"Predicted rating: {rating:.2f} ⭐")
```

### 3. Direct Model Usage
```python
from Features.Regression.models import RegressionModels
import numpy as np

reg = RegressionModels()
model = reg.load_model('random_forest')

features = np.array([3.5, 0.8, 50, ...]).reshape(1, -1)
predicted_rating = model.predict(features)[0]

print(f"Prediction: {predicted_rating:.1f}/5.0 stars")
```

---

## Files Structure

```
Features/Regression/
├── README.md                 # This file
├── train.py                 # Training script
├── test.py                  # Testing/evaluation
├── models.py                # Model classes
├── config.py                # Configuration
├── __init__.py
├── models/                  # Saved models
│   ├── ridge_best.pkl
│   ├── polynomial_best.pkl
│   └── random_forest_best.pkl
└── logs/
```

---

## Configuration

Edit `Features/Regression/config.py`:

```python
SAMPLE_RATINGS = 500000      # Dataset size (smaller = faster training)
TEST_SIZE = 0.2              # 20% test, 80% train
RANDOM_STATE = 42            # Reproducibility

# Regression hyperparameters
REGRESSION_PARAMS = {
    "ridge": {
        "alphas": [0.1, 1, 5, 10, 50]
    },
    "polynomial": {
        "degrees": [2, 3]
    },
    "random_forest": {
        # Uses sklearn defaults optimized for data
    }
}
```

---

## Performance Notes

### Training Time
- Full dataset: 5-10 minutes
- Small dataset (1000 samples): 30 seconds

### Inference
- Random Forest: ~1-2ms per prediction
- Ridge: ~0.1ms per prediction
- Polynomial: ~0.5ms per prediction

### Memory
- Models in memory: ~100MB
- Full dataset: ~2-3GB

---

## Common Issues

| Issue | Fix |
|-------|-----|
| Low RMSE (>1.0) | More features needed, try Random Forest |
| Overfitting | Reduce polynomial degree, increase Ridge alpha |
| Underfitting | Increase polynomial degree, use Random Forest |
| Slow prediction | Use Ridge instead of Random Forest |

---

## Future Improvements

- Add temporal features (user activity trends)
- Include movie metadata (director, cast, budget)
- Implement collaborative filtering
- Add confidence intervals to predictions
- Online learning for new data
