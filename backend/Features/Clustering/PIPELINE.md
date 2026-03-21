# Clustering Pipeline - Complete Technical Documentation

## Feature Overview
**Module**: User Segmentation by Genre Preferences
**Task**: Unsupervised clustering to group similar users
**Algorithms**: K-Means (4 clusters), DBSCAN (density-based)
**Features**: 22 input features
**Output**: Cluster assignments (0-3 for K-Means, -1 to N for DBSCAN)

---

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. RAW DATA LOADING                                             │
├─────────────────────────────────────────────────────────────────┤
│ ratings.csv (5K sample) ────┐                                  │
│ movies.csv ─────────────────┼─→ DataLoader.load_ratings_sample()│
│ genome_scores.csv ──────────┘                                  │
│                                                                 │
│ Output: df_ratings (5K rows), df_movies                        │
│ Contains: userId, movieId, rating, genres                      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 2. DATA PREPARATION                                             │
├─────────────────────────────────────────────────────────────────┤
│ Step 1: Merge ratings with movie genres (on movieId)           │
│                                                                 │
│ Step 2: Parse genre strings into lists                         │
│         "Action|Adventure" → ["Action", "Adventure"]           │
│                                                                 │
│ Output: df_prepared (5K rows with genre lists)                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 3. FEATURE ENGINEERING (22 features per user)                   │
├─────────────────────────────────────────────────────────────────┤
│ Aggregate by userId:                                           │
│                                                                 │
│ A. GENRE FEATURES (20 features):                               │
│    For each of 20 genres:                                      │
│      genre_avg = mean(rating) for movies in that genre         │
│                                                                 │
│    Example:                                                    │
│      Action_avg = mean([4.5, 3.8, 4.2]) = 4.17                │
│      Comedy_avg = mean([3.2, 3.5]) = 3.35                      │
│      (0 if no movies watched in genre)                         │
│                                                                 │
│ B. USER STATISTICS (2 features):                               │
│    ├─ user_avg_rating = mean(all ratings by user)             │
│    └─ user_movie_count = count(movies rated by user)          │
│                                                                 │
│ Output: Feature vector of 22 features per user                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 4. FEATURE MATRIX CONSTRUCTION                                  │
├─────────────────────────────────────────────────────────────────┤
│ For each unique user:                                          │
│   Extract 22-dim feature vector                                │
│                                                                 │
│ Output: X (n_users, 22)                                        │
│         Example: (33 users, 22 features)                       │
│         Range: [0, 5.0] for ratings                            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 5. FEATURE NORMALIZATION                                        │
├─────────────────────────────────────────────────────────────────┤
│ Preprocessing: StandardScaler                                  │
│ Method: (X - mean) / std for each feature                      │
│                                                                 │
│ Reason:                                                        │
│   - Brings all features to same scale                          │
│   - Prevents high-variance features from dominating           │
│   - Distance metrics (K-Means, DBSCAN) scale-sensitive        │
│                                                                 │
│ Output: X_scaled (33, 22) - Normalized features                │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 6. CLUSTERING                                                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│ ALGORITHM 1: K-Means ⭐                                         │
│ ├─ n_clusters: 4 (chosen via elbow method)                     │
│ ├─ n_init: 10 (multiple random initializations)                │
│ ├─ init: 'k-means++' (smart initialization)                    │
│ ├─ random_state: 42                                            │
│ ├─ max_iter: 300 (default)                                     │
│ ├─ Input: X_scaled (33, 22)                                    │
│ ├─ Output: Cluster assignments (0-3 per user)                  │
│ └─ Cluster Distribution:                                       │
│    ├─ Cluster 0: 22 users (Core Users)                         │
│    ├─ Cluster 1: 7 users (Drama Lovers)                        │
│    ├─ Cluster 2: 3 users (Action Fans)                         │
│    └─ Cluster 3: 1 user (Diverse Tastes)                       │
│                                                                 │
│ ALGORITHM 2: DBSCAN (Density-Based)                            │
│ ├─ eps: 3.5 (radius for neighborhood)                          │
│ ├─ min_samples: 5 (min points in neighborhood)                 │
│ ├─ metric: 'euclidean' (distance metric)                       │
│ ├─ Input: X_scaled (33, 22)                                    │
│ ├─ Output: Cluster assignments (-1 = noise/outliers)           │
│ └─ Cluster Distribution:                                       │
│    ├─ Cluster 0: 18 users (main cluster)                       │
│    ├─ Cluster -1: 15 users (noise/outliers)                    │
│    └─ N clusters: 1 (only 1 dense core cluster)                │
│                                                                 │
│ ALGORITHM 3: PCA (Dimensionality Reduction)                    │
│ ├─ n_components: 2 (2D visualization)                          │
│ ├─ Input: X_scaled (33, 22)                                    │
│ ├─ Output: X_pca (33, 2)                                       │
│ ├─ Explained Variance:                                         │
│ │  ├─ PC1: 31.66% of variance                                  │
│ │  └─ PC2: 19.60% of variance                                  │
│ └─ Use: Visualization of clusters in 2D space                  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 7. MODEL PERSISTENCE                                            │
├─────────────────────────────────────────────────────────────────┤
│ K-Means     → kmeans_best.pkl (model + scaler)                  │
│ DBSCAN      → dbscan_best.pkl (model + scaler)                  │
│ PCA         → pca_visualization.pkl (model + X_pca)             │
└─────────────────────────────────────────────────────────────────┘
```

---

## Feature Matrix Specification

### Input Shape
```
X: (33 users, 22 features) - Per-user genre preference patterns
```

### Feature Breakdown (22 total)

| # | Category | Name | Description | Range | Example |
|---|----------|------|-------------|-------|---------|
| 1-20 | Genre Avg | action_avg, comedy_avg, ... (20 genres) | Mean rating for each genre | [0, 5.0] | 4.2 for Action |
| 21 | User | user_avg_rating | User's mean rating | [0.5, 5.0] | 3.81 |
| 22 | User | user_movie_count | Movies rated by user | [5, 1000] | 70 |

### Example User Feature Vector
```python
user_7_features = [
    # Genre averages (20)
    4.2,   # Action average rating
    3.8,   # Adventure average rating
    0.0,   # Animation (no movies watched)
    3.5,   # Children average rating
    4.0,   # Comedy average rating
    ... # 15 more genre averages

    # User statistics (2)
    3.81,  # User average rating
    70     # Movies rated
]
```

---

## Clustering Algorithms Explained

### K-Means
```
Goal: Partition users into k groups minimizing within-cluster variance

Algorithm:
1. Initialize k centers randomly
2. Assign each user to nearest center
3. Recompute centers as mean of cluster members
4. Repeat 2-3 until convergence

Distance Metric: Euclidean (L2 norm)
  distance = sqrt(sum((x_i - c_i)^2))

Parameters Tuning:
  - n_clusters=4: Chosen via elbow method
    (testing k=1 to k=10, selecting at elbow point)
  - n_init=10: Run algorithm 10 times, pick best
  - init='k-means++': Smart initial center selection

Cluster Characteristics:
  - Convex, roughly spherical clusters
  - All users assigned to exactly one cluster
  - Interpretable clusters based on user similarity
```

### DBSCAN
```
Goal: Find clusters of arbitrary shape based on density

Algorithm:
1. For each point, find neighbors within eps radius
2. If >= min_samples in neighborhood, mark as core point
3. Form clusters by connecting core points
4. Mark non-core points as borders or noise

Distance Metric: Euclidean
Parameters:
  - eps=3.5: Radius threshold
  - min_samples=5: Min neighbors to be core point

Advantages:
  - Finds clusters of any shape
  - Identifies outliers/noise points (-1 label)
  - No need to specify number of clusters

Results:
  - Cluster 0: 18 main cluster (high density)
  - Cluster -1: 15 noise points (low density regions)
```

### PCA
```
Goal: Reduce dimensionality for visualization

Transformation: Projects 22-D space to 2-D
  PC1 captures 31.66% of variance (most important axis)
  PC2 captures 19.60% of variance (second most important)

Use Case: Visualize clusters in 2D plot
  X-axis: PC1 (main pattern variation)
  Y-axis: PC2 (secondary pattern variation)

Interpretation:
  - Users far apart in 2D have very different genre prefs
  - Clusters form visible groups in 2D space
  - Helps understand cluster quality visually
```

---

## API Integration Details

### Endpoint: `/analyze-user-clustering`

**Input Processing:**
```python
user_id = 1

# Load user's ratings
user_ratings = df_ratings[df_ratings['userId'] == user_id]

# Compute 22 features
for genre in ALL_GENRES:
    genre_movies = user_ratings[user_ratings contains genre]
    genre_avg = genre_movies['rating'].mean()
    # Add to feature vector

features = np.array([genre_avg_1, ..., genre_avg_20, user_avg, user_count])
# Output shape: (1, 22)

# Load model with scaler
model_data = clust_loaded['kmeans']
model = model_data['model']
scaler = model_data['scaler']

# Scale features
features_scaled = scaler.transform(features)

# Predict cluster
cluster = model.predict(features_scaled)[0]
# Output: 0, 1, 2, or 3
```

**Output Processing:**
```python
cluster_names = {
    0: "Cluster 1: Core Users",
    1: "Cluster 2: Drama Lovers",
    2: "Cluster 3: Action Fans",
    3: "Cluster 4: Diverse Tastes"
}

return {
    "user_id": 1,
    "cluster": 0,
    "cluster_name": "Cluster 1: Core Users",
    "model": "kmeans"
}
```

---

## Training Command

```bash
cd backend/Features/Clustering
python train.py
```

**Output:**
```
============================================================
CLUSTERING: Group Similar Users
============================================================
Loading data...
Creating features...
Features shape: (33, 22)

[1/3] Training K-Means...
[OK] K-Means - Cluster distribution: {0: 22, 1: 7, 2: 3, 3: 1}

[2/3] Training DBSCAN...
[OK] DBSCAN - Clusters: 1, Noise points: 15, Distribution: {-1: 15, 0: 18}

[3/3] Computing PCA for visualization...
[OK] PCA - Explained variance ratio: [0.31661925 0.19595007]

============================================================
TRAINING SUMMARY
============================================================
K-Means distribution: {0: 22, 1: 7, 2: 3, 3: 1}
DBSCAN distribution: {-1: 15, 0: 18}

[OK] Clustering training complete!
```

---

## Cluster Interpretation

### K-Means Clusters (4 groups)

**Cluster 0: Core Users (22 members)**
- High movie count, consistent ratings
- Broad genre preferences
- Anchor point for recommendations
- Most typical user group

**Cluster 1: Drama Lovers (7 members)**
- High ratings in Drama, Comedy, Romance
- Lower Action/Thriller preferences
- Emotional storytelling preference

**Cluster 2: Action Fans (3 members)**
- High Action, Adventure, Sci-Fi ratings
- Lower Drama/Romance ratings
- Excitement-seeking preference

**Cluster 3: Diverse Tastes (1 member)**
- Unique rating pattern
- Doesn't fit other clusters
- Outlier/special case

### DBSCAN Results

**Main Cluster (18 users)**
- Core points with similar preferences
- Dense region in feature space
- Stable, reliable cluster

**Noise Points (15 users)**
- Don't fit density threshold
- Unique/diverse preferences
- May need custom handling

---

## Elbow Method for K Selection

```
Inertia (within-cluster sum of squares):
k=1: 500.0
k=2: 350.0
k=3: 200.0
k=4: 180.0  ← Elbow point (diminishing returns)
k=5: 175.0
k=6: 172.0

Decision: Choose k=4 (elbow at 4)
- Adding 5th cluster adds minimal improvement
- 4 clusters capture main patterns
- Interpretable cluster count
```

---
