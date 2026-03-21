# Visual Feature Representations

All 4 ML features with complete pipelines, algorithms, and data preparation.

---

# 🎬 CLASSIFICATION - Predict User's Favorite Genre

## Pipeline Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT DATA                               │
├─────────────────────────────────────────────────────────────────┤
│  ratings.csv (25M rows)          movies.csv (59K rows)          │
│  - userId                        - movieId                      │
│  - movieId          MERGE        - genres                       │
│  - rating           ────────→    - title                        │
│  - timestamp                                                     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
                    SAMPLE 50,000 ratings
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    DATA PREPARATION                             │
├─────────────────────────────────────────────────────────────────┤
│ For each user:                                                  │
│  1. Parse genres from movie data                               │
│  2. Calculate average rating for each of 20 genres             │
│  3. Calculate proportion of ratings in each genre              │
│  4. Add user overall average rating                            │
│  5. Add user movie count                                       │
│                                                                 │
│ Result: 42 features per user                                   │
│         (20 genres × 2 + 2 user stats)                         │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    FEATURE VECTORS                              │
├─────────────────────────────────────────────────────────────────┤
│ User 1: [4.2, 0.35, 2.1, 0.25, ..., 3.8, 100]                │
│ User 2: [3.1, 0.20, 4.5, 0.60, ..., 3.2, 150]                │
│ User 3: [2.5, 0.10, 3.2, 0.15, ..., 3.6, 80]                 │
│ ...                                                             │
│                                                                 │
│ TARGET: Most watched genre (0-19 index)                        │
│ User 1 → Genre 1 (Action)                                      │
│ User 2 → Genre 5 (Comedy)                                      │
│ User 3 → Genre 8 (Drama)                                       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    ALGORITHM: Decision Tree                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  IF action_avg > 4.0                                           │
│  ├─ THEN → Predict: Action                                     │
│  │                                                              │
│  ELSE IF comedy_avg > 3.5                                      │
│  ├─ THEN → Predict: Comedy                                     │
│  │                                                              │
│  ELSE → Predict: Drama                                         │
│                                                                 │
│  ✓ No scaling needed                                           │
│  ✓ Fast training & prediction                                  │
│  ✓ Interpretable rules                                         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                      OUTPUT & METRICS                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│ Prediction: User 5 → Action (favorite genre)                   │
│ Accuracy: 78%                                                  │
│ Training samples: 5,000+ users                                 │
│                                                                 │
│ Model saved: models/svm_best.pkl                               │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Data Preparation Steps

```
Step 1: LOAD DATA
   ratings.csv (userId, movieId, rating)
        ↓
   movies.csv (movieId, genres)

Step 2: SAMPLE
   50,000 ratings (faster training)

Step 3: MERGE
   Combine ratings with movie genres

Step 4: PARSE GENRES
   "Action|Adventure" → ["Action", "Adventure"]

Step 5: CREATE FEATURES (per user)
   ┌─────────────────────────────┐
   │ Genre Features (20)          │
   ├─────────────────────────────┤
   │ Action avg: 4.2              │
   │ Action prop: 0.30            │
   │ Comedy avg: 2.1              │
   │ Comedy prop: 0.25            │
   │ Drama avg: 3.5               │
   │ Drama prop: 0.25             │
   │ ... (14 more genres)         │
   └─────────────────────────────┘

   ┌─────────────────────────────┐
   │ User Stats (2)               │
   ├─────────────────────────────┤
   │ Overall avg: 3.8             │
   │ Movie count: 100             │
   └─────────────────────────────┘

Step 6: DEFINE TARGET
   Most watched genre index (0-19)

Step 7: TRAIN
   Decision Tree classifier
```

---

# ⭐ REGRESSION - Predict Movie Rating

## Pipeline Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT DATA                               │
├─────────────────────────────────────────────────────────────────┤
│  ratings.csv (25M rows)          movies.csv (59K rows)          │
│  - userId                        - movieId                      │
│  - movieId          MERGE        - genres                       │
│  - rating           ────────→    - title                        │
│  - timestamp                                                     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
                    SAMPLE 50,000 ratings
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    DATA PREPARATION                             │
├─────────────────────────────────────────────────────────────────┤
│ For each rating in dataset:                                     │
│  1. Get the user who made this rating                          │
│  2. Calculate user's average rating (all movies)               │
│  3. Calculate user's rating std deviation                      │
│  4. Count how many movies user rated                           │
│  5. Calculate user's avg rating for each genre                 │
│                                                                 │
│ Result: 23 features per rating                                 │
│         (3 user stats + 20 genre preferences)                   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    FEATURE VECTORS                              │
├─────────────────────────────────────────────────────────────────┤
│ Rating 1: [3.8, 0.9, 100, 4.2, 2.1, 3.5, ...]  → Target: 4.5 │
│ Rating 2: [3.2, 1.1, 150, 3.1, 4.5, 2.8, ...]  → Target: 3.2 │
│ Rating 3: [4.1, 0.7, 80,  4.4, 2.3, 3.1, ...]  → Target: 4.8 │
│ ...                                                             │
│                                                                 │
│ TARGET: Actual rating (0.0 - 5.0)                              │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│              ALGORITHM: Random Forest Regressor                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Tree 1: IF user_avg > 4.0 THEN predict 4.2                   │
│  Tree 2: IF action_avg > 3.5 THEN predict 4.5                 │
│  Tree 3: IF user_count > 100 THEN predict 3.8                 │
│  ...                                                            │
│  Tree 50: (another decision tree)                              │
│                                                                 │
│  FINAL PREDICTION = Average of all 50 trees                    │
│                                                                 │
│  ✓ No scaling needed                                           │
│  ✓ Handles non-linear relationships                            │
│  ✓ Robust to outliers                                          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                      OUTPUT & METRICS                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│ Prediction: User 5 rates Movie 42 → 4.1 stars                 │
│ RMSE: 0.85 stars (average error)                               │
│ Training samples: 50,000 ratings                               │
│                                                                 │
│ Model saved: models/random_forest_best.pkl                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Data Preparation Steps

```
Step 1: LOAD DATA
   ratings.csv (userId, movieId, rating)
        ↓
   movies.csv (movieId, genres)

Step 2: SAMPLE
   50,000 ratings

Step 3: MERGE
   Combine ratings with movie genres

Step 4: PARSE GENRES
   "Action|Sci-Fi" → ["Action", "Sci-Fi"]

Step 5: CREATE FEATURES (per rating)
   ┌──────────────────────────────┐
   │ User Statistics (3)           │
   ├──────────────────────────────┤
   │ User avg rating: 3.8          │
   │ User std dev: 0.9             │
   │ User movie count: 100         │
   └──────────────────────────────┘

   ┌──────────────────────────────┐
   │ Genre Preferences (20)        │
   ├──────────────────────────────┤
   │ User's Action avg: 4.2        │
   │ User's Comedy avg: 2.1        │
   │ User's Drama avg: 3.5         │
   │ ... (17 more genres)          │
   └──────────────────────────────┘

Step 6: DEFINE TARGET
   Actual rating (0.0-5.0)

Step 7: TRAIN
   RandomForest with 50 trees
```

---

# 👥 CLUSTERING - Group Similar Users

## Pipeline Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT DATA                               │
├─────────────────────────────────────────────────────────────────┤
│  ratings.csv (25M rows)          movies.csv (59K rows)          │
│  - userId                        - movieId                      │
│  - movieId          MERGE        - genres                       │
│  - rating           ────────→    - title                        │
│  - timestamp                                                     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
                    SAMPLE 50,000 ratings
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    DATA PREPARATION                             │
├─────────────────────────────────────────────────────────────────┤
│ For each user:                                                  │
│  1. Calculate average rating for each of 20 genres             │
│  2. Add user overall average rating                            │
│  3. Add user movie count                                       │
│                                                                 │
│ Result: 22 features per user                                   │
│         (20 genre preferences + 2 user stats)                   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    FEATURE VECTORS                              │
├─────────────────────────────────────────────────────────────────┤
│ User 1: [4.2, 2.1, 3.5, ..., 3.8, 100]                        │
│ User 2: [3.1, 4.5, 2.8, ..., 3.2, 150]                        │
│ User 3: [2.5, 3.2, 1.5, ..., 3.6, 80]                         │
│ User 4: [4.4, 2.2, 3.1, ..., 3.9, 120]                        │
│ ...                                                             │
│ User N: [3.3, 3.8, 2.9, ..., 3.4, 90]                         │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│              ALGORITHM: K-Means Clustering                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Step 1: Pick 5 random starting cluster centers                │
│                                                                 │
│  Step 2: Assign each user to nearest center                    │
│          User 1 → Cluster 0                                    │
│          User 2 → Cluster 2                                    │
│          User 3 → Cluster 1                                    │
│          ...                                                    │
│                                                                 │
│  Step 3: Recalculate cluster centers based on members          │
│                                                                 │
│  Step 4: Repeat until stable (users don't move)                │
│                                                                 │
│  ✓ No scaling needed                                           │
│  ✓ Fast algorithm                                              │
│  ✓ 5 interpretable groups                                      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    CLUSTER ASSIGNMENTS                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│ Cluster 0: "Action Lovers"                                     │
│            1,200 users with high Action ratings               │
│                                                                 │
│ Cluster 1: "Comedy Fans"                                       │
│            850 users with high Comedy ratings                 │
│                                                                 │
│ Cluster 2: "Drama Enthusiasts"                                 │
│            950 users with high Drama ratings                  │
│                                                                 │
│ Cluster 3: "Genre Neutral"                                     │
│            1,100 users who like all genres equally            │
│                                                                 │
│ Cluster 4: "Indie/Niche"                                       │
│            900 users with specific preferences                │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                      OUTPUT & METRICS                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│ Prediction: User 5 → Cluster 0 (Action Lover)                 │
│ Silhouette Score: 0.52 (reasonable clustering)                 │
│ Training samples: 5,000+ users                                 │
│                                                                 │
│ Model saved: models/kmeans_best.pkl                            │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Data Preparation Steps

```
Step 1: LOAD DATA
   ratings.csv → movies.csv (merge)

Step 2: SAMPLE
   50,000 ratings

Step 3: PARSE GENRES
   "Action|Adventure" → ["Action", "Adventure"]

Step 4: CREATE FEATURES (per user)
   ┌──────────────────────────────┐
   │ Genre Preferences (20)        │
   ├──────────────────────────────┤
   │ Action avg: 4.2               │
   │ Comedy avg: 2.1               │
   │ Drama avg: 3.5                │
   │ ... (17 more genres)          │
   └──────────────────────────────┘

   ┌──────────────────────────────┐
   │ User Stats (2)                │
   ├──────────────────────────────┤
   │ Overall avg: 3.8              │
   │ Movie count: 100              │
   └──────────────────────────────┘

Step 5: TRAIN
   K-Means with k=5 clusters
```

---

# 🎥 RECOMMENDATION - Suggest Movies

## Pipeline Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT DATA                               │
├─────────────────────────────────────────────────────────────────┤
│  ratings.csv (25M rows)          movies.csv (59K rows)          │
│  - userId                        - movieId                      │
│  - movieId          MERGE        - genres                       │
│  - rating           ────────→    - title                        │
│  - timestamp                                                     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
                    SAMPLE 500,000 ratings
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│              DATA PREPARATION: USER-ITEM MATRIX                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│              Movie1  Movie2  Movie3  Movie4  ...                │
│   User 1      4.0     5.0     0       3.0     ...             │
│   User 2      0       4.0     5.0     0       ...             │
│   User 3      3.0     0       3.5     4.0     ...             │
│   ...                                                           │
│                                                                 │
│   0 = Not rated yet                                             │
│   Score = User's rating (1-5)                                  │
│                                                                 │
│   Matrix: [5000 users] × [10000 movies]                        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│         DATA PREPARATION: CONTENT FEATURES MATRIX               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│     Action Adventure Comedy Drama Sci-Fi ... (20 genres)        │
│ Avatar        1      1       0     0      1  ...              │
│ Inception     1      0       0     0      1  ...              │
│ Toy Story     0      0       1     0      0  ...              │
│ ...                                                             │
│                                                                 │
│ 1 = Movie has this genre                                        │
│ 0 = Movie doesn't have this genre                              │
│                                                                 │
│ Matrix: [10000 movies] × [20 genres]                           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│         ALGORITHM 1: COLLABORATIVE FILTERING                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│ Step 1: Apply SVD (Singular Value Decomposition)               │
│         Reduce noise from user-item matrix                     │
│         [5000 × 10000] → [5000 × 50 features]                 │
│                                                                 │
│ Step 2: Train KNN on reduced user vectors                      │
│         Find 5 most similar users to target user               │
│                                                                 │
│ Step 3: Recommend movies rated high by similar users            │
│         But NOT yet rated by target user                       │
│                                                                 │
│ Logic: "Users like you also liked these movies"               │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│         ALGORITHM 2: CONTENT-BASED FILTERING                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│ Step 1: Compute cosine similarity between all movies            │
│         Based on shared genres                                 │
│                                                                 │
│ Step 2: Find movies similar to ones user rated high            │
│                                                                 │
│ Step 3: Recommend similar movies                               │
│                                                                 │
│ Logic: "You liked Action movies, here are similar ones"       │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│            ALGORITHM 3: HYBRID (BEST)                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│ Step 1: Get collaborative recommendations (60%)                │
│         [Avatar, Inception, Matrix, Interstellar, ...]         │
│                                                                 │
│ Step 2: Get content-based recommendations (40%)                │
│         [Avatar 2, Aquaman, Black Panther, ...]                │
│                                                                 │
│ Step 3: Merge and rank by combined score                       │
│         Collaborative weight: 0.6                              │
│         Content-based weight: 0.4                              │
│                                                                 │
│ Result: Balanced recommendations                               │
│         - Discovers unexpected movies (collaborative)          │
│         - Stays true to preferences (content-based)            │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                      OUTPUT & METRICS                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│ Input: User 5, wants 10 recommendations                        │
│                                                                 │
│ Output:                                                         │
│  1. Avatar (ID: 42)                                            │
│  2. Inception (ID: 89)                                         │
│  3. The Matrix (ID: 156)                                       │
│  4. Interstellar (ID: 201)                                     │
│  5. Dune (ID: 324)                                             │
│  6. Avatar 2 (ID: 425)                                         │
│  7. Black Panther (ID: 512)                                    │
│  8. Doctor Strange (ID: 598)                                   │
│  9. Guardians of Galaxy (ID: 645)                              │
│  10. The Avengers (ID: 701)                                    │
│                                                                 │
│ Models saved:                                                   │
│  - models/hybrid_best.pkl (main model)                         │
│  - Contains: SVD, KNN, similarity matrix, user-item matrix     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Data Preparation Steps

```
Step 1: LOAD DATA
   ratings.csv → movies.csv (merge)

Step 2: SAMPLE
   500,000 ratings (larger sample for better recommendations)

Step 3: BUILD USER-ITEM MATRIX
   Rows: Users
   Cols: Movies
   Values: Ratings (or 0 if not rated)

Step 4: BUILD CONTENT FEATURES
   Rows: Movies
   Cols: Genres (20)
   Values: 1 (has genre) or 0 (doesn't have)

Step 5: TRAIN MODELS
   ├─ SVD: Dimensionality reduction
   ├─ KNN: Find similar users
   ├─ Cosine Similarity: Compare movies
   └─ Hybrid: Combine all approaches
```

---

## Summary Comparison

```
┌────────────┬────────────────┬──────────────────┬────────────────┐
│ Feature    │ Goal           │ Algorithm        │ Output         │
├────────────┼────────────────┼──────────────────┼────────────────┤
│ Classif.   │ Favorite genre │ Decision Tree    │ Genre (0-19)   │
├────────────┼────────────────┼──────────────────┼────────────────┤
│ Regression │ Rating         │ RandomForest     │ Score (0-5)    │
├────────────┼────────────────┼──────────────────┼────────────────┤
│ Clustering │ User group     │ K-Means          │ Cluster (0-4)  │
├────────────┼────────────────┼──────────────────┼────────────────┤
│ Recommend  │ Movie list     │ SVD+KNN+Similarity│ Movies + IDs   │
└────────────┴────────────────┴──────────────────┴────────────────┘
```

---

## Data Flow Summary

```
MovieLens Dataset (25M ratings)
        ↓
  SAMPLE (50-500K)
        ↓
  ┌─────┴─────┬──────────┬─────────┐
  ↓           ↓          ↓         ↓
CLASSIF   REGRESSION  CLUSTERING  RECOMMENDATION
  ↓           ↓          ↓         ↓
  42 features 23 features 22 features User-Item + Genre matrices
  ↓           ↓          ↓         ↓
DecisionTree RandomForest K-Means  SVD+KNN+Similarity
  ↓           ↓          ↓         ↓
Genre       Rating      Cluster    Movies
(0-19)      (0-5)       (0-4)      + Titles
```

---

**All 4 features follow the same pattern:**
1. Load & sample data
2. Prepare features from MovieLens data
3. Train algorithm
4. Save model
5. Ready for prediction!
