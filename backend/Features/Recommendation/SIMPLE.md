# Recommendation - Simplified Explanation

## Goal
**Suggest movies a user will probably enjoy** based on their rating history.

Three approaches:
1. **Collaborative Filtering**: "Find similar users, recommend what they liked"
2. **Content-Based**: "Find movies similar to ones you rated high"
3. **Hybrid**: Mix both approaches

---

## Data Needed

### Input Data:
1. **ratings.csv** - All user ratings
   - userId, movieId, rating

2. **movies.csv** - Movie info
   - movieId, title, genres

### Output:
- **Models**: Predict which movies user will like
- Returns: List of movie IDs with titles (e.g., "Avatar", "Inception")

---

## Data Preparation (Steps)

### Step 1: Load Data
```python
Load ratings.csv and movies.csv
Take a sample (e.g., 500,000 rows)
```

### Step 2: Build User-Item Matrix
```
A table showing: "User X rated Movie Y with score Z"

              Movie1  Movie2  Movie3  Movie4  ...
User 1        4.0     5.0     0       3.0    ...
User 2        0       4.0     5.0     0      ...
User 3        3.0     0       3.5     4.0    ...
...

0 = User hasn't rated that movie yet
```

### Step 3: Build Content Features
```
For each movie, create a feature vector:
"Which genres does this movie have?"

Movie "Avatar":        [1, 1, 0, 0, ..., 0]  (Action, Adventure, no Comedy, etc.)
Movie "Inception":     [1, 0, 0, 1, ..., 0]  (Action, Sci-Fi, no Comedy, etc.)
Movie "Toy Story":     [0, 0, 1, 0, ..., 1]  (Comedy, Animation, no Drama, etc.)
```

### Step 4: Prepare for Training
```
Input: User-Item matrix + Content features
Output: Trained models ready to predict
```

---

## Algorithms to Use

### Approach 1: Collaborative Filtering

**Idea**: "Find users similar to me, recommend movies they liked"

```
Step 1: Simplify user data with SVD (reduce noise)
Step 2: Find similar users using KNN
Step 3: Recommend top-rated movies from similar users
```

**Pros:**
- ✅ Discovers unexpected recommendations
- ✅ Works without knowing movie genres

**Cons:**
- ❌ Hard to recommend to new users
- ❌ Large models (needs all user data)

### Approach 2: Content-Based

**Idea**: "Find movies similar to ones I rated high"

```
Step 1: For each movie, calculate genre similarity
Step 2: Find movies similar to user's highly-rated movies
Step 3: Recommend top similar movies
```

**Pros:**
- ✅ Works for new users
- ✅ Explainable (similar genres)
- ✅ Fast

**Cons:**
- ❌ Limited to genre similarity
- ❌ Misses unexpected recommendations

### Approach 3: Hybrid (BEST)

**Idea**: Combine both methods

```
Step 1: Get collaborative recommendations (60%)
Step 2: Get content-based recommendations (40%)
Step 3: Merge and rank by score
```

**Code (Super Simple):**
```python
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

# COLLABORATIVE FILTERING
svd = TruncatedSVD(n_components=50)
user_vectors = svd.fit_transform(user_item_matrix)
knn = NearestNeighbors(n_neighbors=5)
knn.fit(user_vectors)
# Then find similar users and their movies

# CONTENT-BASED
content_similarity = cosine_similarity(movie_genres)
# Then find similar movies

# HYBRID
collab_recs = get_collaborative_recommendations(user_id)
content_recs = get_content_recommendations(user_id, user_item_matrix)
hybrid_recs = merge_and_rank(collab_recs, content_recs)
```

---

## Complete Pipeline

```
1. Load data (ratings.csv, movies.csv)
   ↓
2. Sample 500,000 rows
   ↓
3. Build user-item matrix
   ↓
4. Build genre features
   ↓
5. Train BOTH models:
   - Collaborative (SVD + KNN)
   - Content-based (similarity matrix)
   ↓
6. Save both models
   ↓
DONE!
```

---

## File Structure

```
Recommendation/
├── train_simple.py
├── models/
│   ├── collaborative_best.pkl
│   ├── content_best.pkl
│   └── hybrid_best.pkl
├── SIMPLE.md            ← This file
└── config.py
```

---

## Example Usage

**Input:**
- User ID: 5
- Number of recommendations: 10
- Algorithm: "hybrid"

**Process:**
1. Find users similar to User 5
2. See what they rated high
3. Find movies similar to User 5's high ratings
4. Combine both lists
5. Return top 10

**Output:**
```json
{
  "user_id": 5,
  "algorithm": "hybrid",
  "recommendations": [
    {"movie_id": 42, "title": "Inception"},
    {"movie_id": 89, "title": "Avatar"},
    {"movie_id": 156, "title": "The Matrix"},
    {"movie_id": 201, "title": "Interstellar"},
    ...
  ]
}
```

---

## When to Use Each Algorithm

| Need | Algorithm |
|------|-----------|
| Discover unexpected movies | Collaborative |
| Explain why recommended | Content-Based |
| Best overall results | Hybrid ✅ |
| New user (no history) | Content-Based |
| Fast prediction | Content-Based |

---

## Quality Metrics

**Coverage**: "Does it recommend diverse movies?"
- Should recommend both popular and niche movies

**Relevance**: "Are recommendations good?"
- Compare with user's actual ratings
- See if recommended movies get high ratings

---

## Why This Works

### Collaborative Filtering:
"If User A and User B rated movies similarly, they probably have similar taste"

### Content-Based:
"If I rated Action movies high, I'll probably like other Action movies"

### Hybrid:
Combines both insights for best results!

---

## Notes

- **Large models**: SVD reduces size but still big (100-150MB)
- **Fast prediction**: Both methods predict in milliseconds
- **No scaling needed**: Works with raw data
- **Hybrid is recommended**: Best accuracy and coverage

---

## Simple Summary

```
Classification: "What's your favorite genre?"
Regression:     "How much will you rate this movie?"
Clustering:     "Which user group are you in?"
Recommendation: "Here are movies you might like!"
```

All work together to understand and serve users! 🎬
