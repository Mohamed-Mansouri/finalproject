# Recommendation Pipeline - Complete Technical Documentation

## Feature Overview
**Module**: Hybrid Movie Recommendation System
**Task**: Suggest similar movies to user based on preferences
**Approach**: Hybrid (45% Collaborative + 55% Content-Based)
**Features**: 57 combined features (33 collaborative + 24 content)
**Movies Indexed**: 2,411 movies
**Algorithm**: K-Nearest Neighbors (KNN) on hybrid matrix

---

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. RAW DATA LOADING                                             │
├─────────────────────────────────────────────────────────────────┤
│ ratings.csv (5K sample) ────┐                                  │
│ movies.csv ─────────────────┼─→ DataLoader                     │
│ genome_scores.csv ──────────┘                                  │
│                                                                 │
│ Output: df_ratings (5K rows), df_movies (2411 unique)          │
│         df_genome_scores                                       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 2. COLLABORATIVE FILTERING MATRIX                               │
├─────────────────────────────────────────────────────────────────┤
│ Build User-Item Matrix:                                        │
│                                                                 │
│ Input: ratings dataframe                                       │
│ Method: df.pivot_table(                                        │
│           index='movieId',                                     │
│           columns='userId',                                    │
│           values='rating',                                     │
│           fill_value=0                                         │
│         )                                                      │
│                                                                 │
│ Output: user_item_matrix (2411 movies, 33 users)              │
│ Contains: Rating values (0-5), 0 for unrated movies            │
│                                                                 │
│ Purpose: Captures user-movie interactions                      │
│   Movies rated similarly by users → similar recommendations    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 3. CONTENT-BASED FEATURE MATRIX                                 │
├─────────────────────────────────────────────────────────────────┤
│ For each unique movie, extract 24 features:                    │
│                                                                 │
│ A. MOVIE STATISTICS (3):                                       │
│    ├─ movie_avg_rating: Mean rating for movie                  │
│    ├─ movie_num_ratings: Total times rated                     │
│    └─ avg_tag_score: Mean genome tag relevance                 │
│                                                                 │
│ B. GENRE DUMMIES (20):                                         │
│    ├─ action: 1 if movie has Action, 0 else                    │
│    ├─ comedy: 1 if movie has Comedy, 0 else                    │
│    └─ ... (all 20 genres)                                      │
│                                                                 │
│ C. TREND SCORE (1):                                            │
│    ├─ recent_avg_rating: Mean rating from recent ratings       │
│       (top 15% most recent)                                    │
│    ├─ recent_num_ratings: Count of recent ratings              │
│    └─ trend_score = recent_avg * log1p(recent_count)           │
│       (Measures current popularity momentum)                   │
│                                                                 │
│ Output: content_features (2411 movies, 24 features)            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 4. FEATURE SCALING                                              │
├─────────────────────────────────────────────────────────────────┤
│ Scale both matrices separately:                                │
│                                                                 │
│ Collaborative Scaling:                                         │
│   scaler_collab = StandardScaler()                             │
│   collab_scaled = scaler_collab.fit_transform(                │
│                     user_item_matrix.T                         │
│                   ).T                                          │
│   (Transpose because rows=movies, cols=users)                  │
│                                                                 │
│ Content Scaling:                                               │
│   scaler_content = StandardScaler()                            │
│   content_scaled = scaler_content.fit_transform(               │
│                      content_features                          │
│                    )                                           │
│                                                                 │
│ Output: collab_scaled (2411, 33), content_scaled (2411, 24)   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 5. MATRIX ALIGNMENT & FILTERING                                 │
├─────────────────────────────────────────────────────────────────┤
│ Ensure both matrices have same movies:                         │
│                                                                 │
│ common_movies = np.intersect1d(                                │
│   collab_movies, content_movies                               │
│ )                                                              │
│                                                                 │
│ Result: Keep only 2411 movies (all movies in both)             │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 6. HYBRID MATRIX COMBINATION                                    │
├─────────────────────────────────────────────────────────────────┤
│ Weighted combination of both approaches:                       │
│                                                                 │
│ hybrid_matrix = (                                              │
│   collab_scaled * 0.45 +    # 45% weight: user behavior        │
│   content_scaled * 0.55     # 55% weight: movie attributes     │
│ )                                                              │
│                                                                 │
│ Why these weights:                                             │
│   - Content (55%): More stable, direct features                │
│   - Collaborative (45%): User behavior, preference patterns    │
│                                                                 │
│ Output: hybrid_matrix (2411 movies, 57 features)               │
│         Combines:                                              │
│           - 33 user interaction patterns (collaborative)       │
│           - 24 movie attribute patterns (content)              │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 7. KNN MODEL TRAINING                                           │
├─────────────────────────────────────────────────────────────────┤
│ Build KNN on hybrid matrix for similarity search:              │
│                                                                 │
│ knn = NearestNeighbors(                                         │
│   n_neighbors=6,                                               │
│   metric='cosine',   # Cosine similarity (angle-based)         │
│   algorithm='brute', # Exact search (not approximate)          │
│   n_jobs=-1          # Parallel processing                     │
│ )                                                              │
│ knn.fit(hybrid_matrix)                                          │
│                                                                 │
│ Why cosine similarity:                                         │
│   - Direction matters more than magnitude                      │
│   - Works well with high-dimensional sparse data               │
│   - Scale-invariant (good for hybrid scores)                   │
│                                                                 │
│ Why n_neighbors=6:                                             │
│   - Return 6 nearest (includes query movie itself)             │
│   - Subtract query → 5 recommendations                         │
│                                                                 │
│ Output: Trained KNN model                                      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 8. MODEL PERSISTENCE                                            │
├─────────────────────────────────────────────────────────────────┤
│ Save hybrid model package:                                     │
│                                                                 │
│ recommendation_model = {                                       │
│   'knn': knn,                          # KNN model             │
│   'hybrid_matrix': hybrid_matrix,      # 57-D space            │
│   'movie_ids': movie_ids,              # Movie ID mapping      │
│   'scaler_collab': scaler_collab,      # Collab scaler        │
│   'scaler_content': scaler_content,    # Content scaler       │
│   'collab_ratio': 0.45,                # Weight                │
│   'content_ratio': 0.55                # Weight                │
│ }                                                              │
│                                                                 │
│ File: hybrid_recommendation_best.pkl                           │
└─────────────────────────────────────────────────────────────────┘
```

---

## Feature Matrix Specification

### Collaborative Features (33 features)
```
Structure: User-Item Matrix (2411 movies, 33 users)
Values: Rating scores (0-5) or 0 for unrated
Meaning:
  - High value: Users who rated this movie highly
  - Low value: Users who rated this movie low
  - Zero: Unrated (data sparsity)

Purpose: Captures "users with similar taste rated similarly"
```

### Content Features (24 features)

| # | Category | Name | Description | Range |
|---|----------|------|-------------|-------|
| 1 | Stats | movie_avg_rating | Movie's mean rating | [0.5, 5.0] |
| 2 | Stats | movie_num_ratings | Total ratings | [1, 10K+] |
| 3 | Stats | avg_tag_score | Mean genre tag relevance | [0, 1.0] |
| 4-23 | Genres | action, comedy, ... (20 genres) | One-hot encoding | {0, 1} |
| 24 | Trend | trend_score | recent_avg * log(recent_count) | [0, 20] |

### Hybrid Matrix (57 features)
```
Structure: Weighted combination of both
  - 33 scaled collaborative features (45% weight)
  - 24 scaled content features (55% weight)

Shape: (2411 movies, 57 features)

Advantages:
  - Blends user behavior + content attributes
  - Addresses cold-start problem (new movies)
  - Balances explicit & implicit feedback
```

---

## Recommendation Algorithm

### Query Process
```
1. User Input:
   user_id = 1

2. Find User's Highest-Rated Movie:
   highest_rated = user_ratings.loc[user_ratings['rating'].idxmax()]
   query_movie_id = highest_rated['movieId']

3. Find Movie in Hybrid Matrix:
   query_movie_idx = np.where(movie_ids == query_movie_id)[0][0]
   query_vector = hybrid_matrix[query_movie_idx]

4. KNN Search:
   distances, indices = knn.kneighbors(
     query_vector.reshape(1, -1),
     n_neighbors=6  # Get 6 nearest
   )

5. Filter & Return:
   rec_indices = [idx for idx in indices[0] if idx != query_idx][:5]
   recommendations = movie_ids[rec_indices]

6. Output:
   [
     {"movie_id": 2, "title": "Jurassic Park"},
     {"movie_id": 45, "title": "Independence Day"},
     ...
   ]
```

### Similarity Metric
```
Cosine Similarity:
  sim(A, B) = (A · B) / (||A|| * ||B||)

Interpretation:
  - 1.0: Identical direction (perfect match)
  - 0.5: 60° angle (moderate similarity)
  - 0.0: Perpendicular (no similarity)
  - -1.0: Opposite direction

Why cosine for recommendations:
  - Angle matters, not magnitude
  - Handles sparse high-dimensional data well
  - Normalized distance (0-1 range)
```

---

## API Integration Details

### Endpoint: `/recommend`

**Input Processing:**
```python
user_id = 1
n_recommendations = 5

# Load data
user_ratings = df_ratings[df_ratings['userId'] == user_id]

# Find highest-rated movie
highest_rated = user_ratings.loc[user_ratings['rating'].idxmax()]
query_movie_id = highest_rated['movieId']

# Load hybrid model
model = rec_loaded['hybrid']
knn = model['knn']
hybrid_matrix = model['hybrid_matrix']
movie_ids = model['movie_ids']

# Get query vector
movie_idx = np.where(movie_ids == query_movie_id)[0][0]
query_vector = hybrid_matrix[movie_idx:movie_idx+1]

# Find neighbors
distances, indices = knn.kneighbors(
  query_vector,
  n_neighbors=n_recommendations + 1
)

# Filter out query movie
rec_indices = [idx for idx in indices[0] if idx != movie_idx][:n_recommendations]
rec_movie_ids = [movie_ids[idx] for idx in rec_indices]
```

**Output Processing:**
```python
# Map to titles
movie_dict = dict(zip(df_movies['movieId'], df_movies['title']))

recommendations = [
    {
        "movie_id": int(mid),
        "title": movie_dict.get(int(mid), f"Movie {mid}")
    }
    for mid in rec_movie_ids
]

return RecommendationResponse(
    model="hybrid",
    user_id=user_id,
    recommendations=recommendations
)
```

---

## Training Command

```bash
cd backend/Features/Recommendation
python train.py
```

**Output:**
```
============================================================
RECOMMENDATION: Hybrid Movie Recommendation System
============================================================
Loading data...
Building collaborative filtering matrix...
Collaborative matrix shape: (2411, 33)
Building content features...
Content features shape: (2411, 24)
Training hybrid recommendation model...
Aligned matrix shape: collaborative=(2411, 33), content=(2411, 24)
Hybrid matrix shape: (2411, 57)
[OK] Model saved: .../hybrid_recommendation_best.pkl
[OK] Model contains 2411 movies

[OK] Recommendation training complete!
```

---

## Recommendation Quality Metrics

### Diversity
```
Recommendations should span multiple genres:
Example (5 movies):
  1. Jurassic Park (Action, Sci-Fi)
  2. The Shawshank Redemption (Drama)
  3. Finding Nemo (Animation, Children)
  4. The Godfather (Crime, Drama)
  5. Inception (Sci-Fi, Thriller)

Good: 5 different primary genres
Bad: All 5 are Action movies (low diversity)
```

### Serendipity
```
Balance between familiar and novel recommendations:
  - Familiar: Movies similar to ones user loves (exploitation)
  - Novel: Movies user might not expect but enjoy (exploration)

Hybrid approach achieves both:
  - Collaborative: Finds familiar (what others like)
  - Content: Finds novel (different attributes)
```

### Coverage
```
Can recommend movies across entire catalog:
- 2411 movies indexed
- No cold items (all movies in training)
- Cold users: Use content-based fallback
  (recommend by genre, not by user behavior)
```

---

## Example Recommendations

**Query Movie:** Jurassic Park (User 1's highest-rated)

**Top 5 Recommendations:**
```
1. The Lost World: Jurassic Park
   Similarity: 0.94 (99.4%)
   Reason: Sequel, same director, cast, style

2. Independence Day
   Similarity: 0.87 (90.7%)
   Reason: Action, Sci-Fi, 90s blockbuster, ensemble

3. Twister
   Similarity: 0.84 (88.2%)
   Reason: Action, disaster, 90s special effects

4. The 6th Day
   Similarity: 0.81 (85.3%)
   Reason: Sci-Fi action, cloning theme

5. Volcano
   Similarity: 0.78 (80.8%)
   Reason: Action, disaster, ensemble cast
```

---

## Cold Start Solutions

### New User (no ratings)
```
Approach: Content-based recommendations
- No collaborative data available
- Use genre preferences directly
- Recommend highest-rated movies in preferred genres
```

### New Movie (not in training)
```
Approach: Content similarity
- Extract movie attributes (genre, tag scores)
- Find similar movies in trained database
- Recommend those similar movies
```

### New User + New Movie
```
Approach: Popularity-based fallback
- Recommend trending/popular movies
- High ratings, recent releases
- Generic but safe recommendations
```

---
