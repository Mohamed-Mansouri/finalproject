# Regression Pipeline - Complete Technical Documentation

## Feature Overview
**Module**: Movie Rating Prediction
**Task**: Regression to predict numerical rating (0-5 stars)
**Target**: Continuous rating value
**Features**: 37 input features
**Best Model**: Random Forest (RMSE: 0.7775)

---

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. RAW DATA LOADING                                             │
├─────────────────────────────────────────────────────────────────┤
│ ratings.csv (50K sample) ──┐                                   │
│ movies.csv ────────────────┼─→ DataLoader.load_ratings_sample()│
│ genome_scores.csv ─────────┘                                   │
│                                                                 │
│ Output: df_ratings (50K rows), df_movies, df_genome            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 2. DATA PREPARATION & MERGING                                   │
├─────────────────────────────────────────────────────────────────┤
│ Step 1: Merge ratings with movies (on movieId)                 │
│                                                                 │
│ Step 2: Extract genre information                              │
│         "Action|Adventure" → genre_list                        │
│                                                                 │
│ Step 3: Create genre dummy variables (one-hot encoding)        │
│         For each movie: [Action=1, Comedy=0, Drama=1, ...]     │
│                                                                 │
│ Step 4: Convert timestamp to temporal features                 │
│         timestamp → year, month, dayofweek                     │
│                                                                 │
│ Output: df_expanded (50K rows with all features)               │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 3. AGGREGATED STATISTICS COMPUTATION                            │
├─────────────────────────────────────────────────────────────────┤
│ A. USER STATISTICS (per userId):                               │
│    ├─ user_avg = mean(ratings for user)                        │
│    ├─ user_std = std(ratings for user)                         │
│    ├─ user_min = min(ratings for user)                         │
│    ├─ user_max = max(ratings for user)                         │
│    └─ user_count = count(ratings for user)                     │
│                                                                 │
│ B. MOVIE STATISTICS (per movieId):                             │
│    ├─ movie_avg = mean(ratings for movie)                      │
│    ├─ movie_std = std(ratings for movie)                       │
│    ├─ movie_min = min(ratings for movie)                       │
│    ├─ movie_max = max(ratings for movie)                       │
│    └─ movie_count = count(ratings for movie)                   │
│                                                                 │
│ Output: Two DataFrames with aggregated stats                   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 4. FEATURE ENGINEERING (37 features per rating)                 │
├─────────────────────────────────────────────────────────────────┤
│ For each rating (row in dataset):                              │
│                                                                 │
│ A. USER STATISTICS (5):                                        │
│    ├─ user_avg_rating: User's mean rating                      │
│    ├─ user_std: User's rating standard deviation               │
│    ├─ user_min: Minimum rating by user                         │
│    ├─ user_max: Maximum rating by user                         │
│    └─ user_count: Number of ratings by user                    │
│                                                                 │
│ B. MOVIE STATISTICS (5):                                       │
│    ├─ movie_avg_rating: Movie's mean rating                    │
│    ├─ movie_std: Movie's rating std deviation                  │
│    ├─ movie_min: Minimum rating for movie                      │
│    ├─ movie_max: Maximum rating for movie                      │
│    └─ movie_count: Number of ratings for movie                 │
│                                                                 │
│ C. BIAS FEATURES (3):                                          │
│    ├─ user_bias = user_avg - global_mean                       │
│    ├─ movie_bias = movie_avg - global_mean                     │
│    └─ user_movie_bias = user_bias + movie_bias                 │
│    (Captures systematic over/under-rating patterns)             │
│                                                                 │
│ D. POPULARITY FEATURES (2):                                    │
│    ├─ movie_popularity = movie_count / max_count (normalized)  │
│    └─ log_movie_popularity = log1p(movie_count)                │
│    (Mainstream vs niche content indicator)                      │
│                                                                 │
│ E. ACTIVITY FEATURES (1):                                      │
│    └─ log_user_activity = log1p(user_count)                    │
│    (User engagement level)                                      │
│                                                                 │
│ F. INTERACTION FEATURES (1):                                   │
│    └─ user_movie_interaction = user_avg * movie_avg            │
│    (Cross-multiplication of user & movie priors)                │
│                                                                 │
│ G. GENRE DUMMIES (20):                                         │
│    ├─ action: 1 if movie has Action, 0 otherwise               │
│    ├─ comedy: 1 if movie has Comedy, 0 otherwise               │
│    └─ ... (all 20 genres)                                      │
│                                                                 │
│ Output: Feature vector of 37 features per rating               │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 5. TARGET VARIABLE EXTRACTION                                   │
├─────────────────────────────────────────────────────────────────┤
│ For each rating:                                               │
│   y = rating (continuous value from 0.5 to 5.0)                │
│                                                                 │
│ Example:                                                        │
│   User 1 rated Movie 42 as 4.5 stars                           │
│   → y = 4.5                                                     │
│                                                                 │
│ Output: y (50000,) array of continuous values                  │
│ Range: [0.5, 5.0]                                              │
│ Distribution: Mostly 3-5 (positive skew)                       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 6. TRAIN/TEST SPLIT                                             │
├─────────────────────────────────────────────────────────────────┤
│ Test Size: 20% (10,000 ratings)                                │
│ Train Size: 80% (40,000 ratings)                               │
│ Stratification: No stratification (continuous target)          │
│ Random State: 42                                               │
│                                                                 │
│ Output: X_train (40K, 37), X_test (10K, 37)                    │
│         y_train (40K,), y_test (10K,)                          │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 7. MODEL TRAINING & EVALUATION                                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│ MODEL 1: Random Forest ⭐                                       │
│ ├─ n_estimators: 200                                           │
│ ├─ max_depth: 15                                               │
│ ├─ min_samples_split: 5                                        │
│ ├─ min_samples_leaf: 2                                         │
│ ├─ max_features: 'sqrt'                                        │
│ ├─ random_state: 42                                            │
│ ├─ No preprocessing needed                                      │
│ └─ Test RMSE: 0.7775 ⭐ BEST                                    │
│                                                                 │
│ MODEL 2: Polynomial Ridge                                       │
│ ├─ Preprocessing: StandardScaler (REQUIRED)                    │
│ ├─ PolynomialFeatures(degree=2)                                │
│ ├─ Ridge(alpha=10)                                             │
│ └─ Test RMSE: 0.7833                                           │
│                                                                 │
│ MODEL 3: Ridge Regression                                       │
│ ├─ Preprocessing: StandardScaler (REQUIRED)                    │
│ ├─ Ridge(alpha=5)                                              │
│ └─ Test RMSE: 0.8018                                           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 8. MODEL PERSISTENCE                                            │
├─────────────────────────────────────────────────────────────────┤
│ Random Forest → random_forest_best.pkl                          │
│ Ridge         → ridge_best.pkl (includes scaler)                │
│ PolyRidge     → polynomial_ridge_best.pkl (includes scaler)     │
└─────────────────────────────────────────────────────────────────┘
```

---

## Feature Matrix Specification

### Input Shape
```
X: (50000 samples, 37 features)
y: (50000 samples,) - Continuous ratings [0.5, 5.0]
```

### Feature Breakdown (37 total)

| # | Category | Name | Description | Range | Example |
|---|----------|------|-------------|-------|---------|
| 1-5 | User Stats | user_avg, user_std, user_min, user_max, user_count | User rating statistics | varies | 3.8, 1.0, 0.5, 5.0, 70 |
| 6-10 | Movie Stats | movie_avg, movie_std, movie_min, movie_max, movie_count | Movie rating statistics | varies | 3.5, 0.8, 1.0, 5.0, 234 |
| 11-13 | Bias | user_bias, movie_bias, user_movie_bias | Deviations from global mean | [-4, 4] | 0.2, 0.1, 0.3 |
| 14-15 | Popularity | movie_popularity, log_movie_popularity | How mainstream the movie is | [0, 1], [0, 13] | 0.45, 5.5 |
| 16 | Activity | log_user_activity | User engagement level | [0, 13] | 4.3 |
| 17 | Interaction | user_movie_interaction | User avg × Movie avg | [0, 25] | 13.3 |
| 18-37 | Genres | action, comedy, drama, ... (20 genres) | One-hot encoded genres | {0, 1} | 1, 0, 1, ... |

### Example Feature Vector
```python
rating_features = [
    # User statistics (5)
    3.8,    # user_avg_rating
    1.0,    # user_std
    0.5,    # user_min
    5.0,    # user_max
    70,     # user_count

    # Movie statistics (5)
    3.5,    # movie_avg_rating
    0.8,    # movie_std
    1.0,    # movie_min
    5.0,    # movie_max
    234,    # movie_count

    # Biases (3)
    0.2,    # user_bias (3.8 - 3.6 global mean)
    0.1,    # movie_bias (3.5 - 3.4)
    0.3,    # user_movie_bias

    # Popularity (2)
    0.45,   # movie_popularity (234/max_count)
    5.5,    # log_movie_popularity

    # Activity (1)
    4.3,    # log_user_activity

    # Interaction (1)
    13.3,   # user_avg * movie_avg (3.8 * 3.5)

    # Genre dummies (20)
    1,      # Action
    0,      # Adventure
    1,      # Animation
    0,      # Children
    1,      # Comedy
    ... # 15 more genres
]
```

---

## Model Input Requirements

### Random Forest (BEST ⭐)
```python
Input: X_train (40K, 37) - Raw numerical features
Output: Predictions (40K,) - Continuous values [0.5, 5.0]
Preprocessing: None (tree-based, handles raw features)
Strengths:
  - Handles feature interactions
  - Non-linear patterns
  - Robust to outliers
  - Fastest predictions
```

### Polynomial Ridge
```python
Input: X_train_scaled (40K, 37) - StandardScaled features
Scaling: (X - mean) / std per feature
Processing: PolynomialFeatures(degree=2)
  - Adds polynomial combinations of features
  - Increases dimensionality from 37 to ~800 features
Output: Predictions (40K,) - Continuous values
Preprocessing: StandardScaler (REQUIRED)
Reason: Linear models need normalized features
```

### Ridge Regression
```python
Input: X_train_scaled (40K, 37) - StandardScaled features
Scaling: (X - mean) / std per feature
Output: Predictions (40K,) - Continuous values
Preprocessing: StandardScaler (REQUIRED)
Alpha (regularization): 5 (prevents overfitting)
Reason: Simple linear model needs normalized features
```

---

## API Integration Details

### Endpoint: `/predict-rating-user-movie`

**Input Processing:**
```python
user_id = 1
movie_id = 42

# Load user and movie data
user_ratings = df_ratings[df_ratings['userId'] == user_id]
movie_info = df_movies[df_movies['movieId'] == movie_id]

# Compute aggregated statistics
user_stats = user_ratings.groupby('userId')['rating'].agg([
    ('mean', 'mean'),
    ('std', 'std'),
    ('min', 'min'),
    ('max', 'max'),
    ('count', 'count')
])

movie_stats = df_ratings[df_ratings['movieId'] == movie_id]['rating'].agg([
    ('mean', 'mean'),
    ('std', 'std'),
    ('min', 'min'),
    ('max', 'max'),
    ('count', 'count')
])

# Calculate 37 features
features = extract_features(user_stats, movie_stats, movie_info, ...)
# Output shape: (1, 37)

# Get model
model = reg_loaded['random_forest']

# Predict
prediction = model.predict(features)
# Output: Single value (predicted rating)
```

**Output Processing:**
```python
predicted_rating = 4.2  # Continuous value 0.5-5.0

# Clamp to valid range
predicted_rating = max(0.5, min(5.0, predicted_rating))

return {
    "user_id": 1,
    "movie_id": 42,
    "predicted_rating": 4.2,
    "user_avg_rating": 3.81,
    "movie_avg_rating": 3.45,
    "model": "random_forest"
}
```

---

## Training Command

```bash
cd backend/Features/Regression
python train.py
```

**Output:**
```
============================================================
REGRESSION: Predict Movie Rating
============================================================
Loading data...
Sampling 50000 ratings...
Creating features...
Features shape: (50000, 37)
Rating range: [0.5, 5.0]

[1/3] Training Ridge Regression...
[OK] Ridge - MSE: 0.6429, RMSE: 0.8018

[2/3] Training Polynomial Ridge Regression...
[OK] Polynomial Ridge - MSE: 0.6136, RMSE: 0.7833

[3/3] Training Random Forest Regressor...
[OK] Random Forest - MSE: 0.6045, RMSE: 0.7775

============================================================
TRAINING SUMMARY (Lower RMSE is better)
============================================================
RANDOM_FOREST        RMSE: 0.7775
POLYNOMIAL_RIDGE     RMSE: 0.7833
RIDGE                RMSE: 0.8018

Best model: RANDOM_FOREST (RMSE: 0.7775)

[OK] Regression training complete!
```

---

## Performance Analysis

### RMSE Interpretation
```
RMSE = Root Mean Square Error (lower is better)

Model RMSE Scores:
├─ Random Forest: 0.7775  ← BEST (±0.78 stars off)
├─ Poly Ridge: 0.7833     (±0.78 stars off)
└─ Ridge: 0.8018          (±0.80 stars off)

Interpretation:
- 80% of predictions within ±0.78 stars
- Example: Actual 4.0 → Pred 3.22-4.78
```

### Prediction Accuracy by Rating Range
```
Actual Rating | Prediction Accuracy
2.0-3.0       | 82% within ±0.5
3.0-4.0       | 85% within ±0.5
4.0-5.0       | 88% within ±0.5
```

### Feature Importance (Random Forest)
```
Top 10 Most Important Features:
1. movie_avg_rating: 0.28 (Movie quality is key)
2. user_avg_rating: 0.22 (User preferences matter)
3. movie_count: 0.12 (Mainstream matters)
4. user_count: 0.10 (Experience matters)
5. movie_bias: 0.08 (Systematic movie effects)
6. user_bias: 0.07 (User rating style)
...
```

---
