# Clustering - Simplified Explanation

## Goal
**Group similar users together** based on their movie preferences.

Think of it like: "Find groups of users who like the same types of movies"

---

## Data Needed

### Input Data:
1. **ratings.csv** - User ratings
   - userId: Which user
   - movieId: Which movie
   - rating: Score (1-5 stars)

2. **movies.csv** - Movie info
   - movieId: Matches above
   - genres: Movie genres

### Output:
- **Model**: Assigns each user to a cluster (0, 1, 2, 3, 4)

Example groups:
- Cluster 0: "Action lovers"
- Cluster 1: "Drama fans"
- Cluster 2: "Comedy enthusiasts"
- etc.

---

## Data Preparation (Steps)

### Step 1: Load Data
```python
Load ratings.csv and movies.csv
Take a sample (e.g., 50,000 rows)
```

### Step 2: Merge Data
```python
Combine ratings with movie genres
```

### Step 3: Create Features
For **each user**, calculate:

**Features 1-20: Genre Preferences**
```
For each of 20 genres:
"What's the average rating this user gave to THIS genre?"

User's Action movies: [4, 5, 4] → Average = 4.3
User's Comedy movies: [2, 3, 2] → Average = 2.3
User's Drama movies: [3, 4, 3] → Average = 3.3
... (17 more genres)
```

**Feature 21: User's Overall Average**
```
All movies: [3, 4, 5, 3, 4] → Average = 3.8
```

**Feature 22: User's Movie Count**
```
Total movies rated: 100
```

### Step 4: Prepare Training Data
```
Features Matrix: 22 columns per user

User 1: [4.3, 2.3, 3.3, ..., 3.8, 100]
User 2: [4.1, 2.1, 3.5, ..., 3.9, 120]
User 3: [2.0, 4.5, 2.1, ..., 3.2, 80]
... (thousands of users)

Goal: Group similar users together
```

---

## Algorithm to Use

### Best Choice: **K-Means Clustering**

**Why K-Means?**
- ✅ Simple, fast
- ✅ No scaling needed
- ✅ Easy to understand
- ✅ Works well for user segmentation
- ✅ Fixed number of groups (easy to interpret)

**How it works:**
```
Step 1: Pick 5 random starting points (cluster centers)

Step 2: Assign each user to nearest center
        "User 1 is closest to Center A"
        "User 2 is closest to Center B"

Step 3: Recalculate cluster centers based on users assigned

Step 4: Repeat until stable (users don't move clusters)

Result: 5 clusters of similar users
```

**Visualization:**
```
Cluster 0: Users with high Action/Thriller ratings → "Action Lovers"
Cluster 1: Users with high Comedy ratings → "Comedy Fans"
Cluster 2: Users with high Drama ratings → "Drama Enthusiasts"
Cluster 3: Users who like everything → "Genre-Neutral"
Cluster 4: Users with specific niche preferences → "Indie Film Fans"
```

### Code (Super Simple)
```python
from sklearn.cluster import KMeans

# Train with 5 clusters
model = KMeans(n_clusters=5, random_state=42)
model.fit(features)

# Predict - which cluster is a user in?
cluster = model.predict(new_user_features)[0]
# Returns: 0, 1, 2, 3, or 4
```

---

## Complete Pipeline

```
1. Load data (ratings.csv, movies.csv)
   ↓
2. Sample 50,000 rows
   ↓
3. For each user:
   - Calculate 20 genre preferences
   - Calculate user average rating
   - Calculate user count
   ↓
4. Train K-Means with 5 clusters
   ↓
5. Save model
   ↓
DONE!
```

---

## File Structure

```
Clustering/
├── train_simple.py       ← Run this to train
├── models/
│   └── kmeans_best.pkl   ← Saved model
├── SIMPLE.md             ← This file
└── config.py             ← Genre list
```

---

## Quality Metric

- **Silhouette Score**: 0.45-0.65 (higher = better)
- **What it means**: Users in same cluster are similar, users in different clusters are different

---

## Example Usage

**Input:**
- User ID: 5
- User's rating history: 100+ movies

**Features created:**
```
Action avg: 4.1
Comedy avg: 2.3
Drama avg: 3.5
... (17 more genres)
User avg: 3.6
User count: 100
```

**Model assigns:** Cluster 0

**Output:**
```json
{
  "user_id": 5,
  "cluster": 0,
  "cluster_name": "Action Lovers",
  "user_stats": {
    "movies_rated": 100,
    "average_rating": 3.6
  }
}
```

**What it means:** User 5 belongs to the "Action Lovers" cluster because their ratings match other Cluster 0 users.

---

## Business Use Cases

**Marketing:**
- Send "Action" recommendations to Cluster 0
- Send "Comedy" recommendations to Cluster 1
- Send "Drama" recommendations to Cluster 2

**User Retention:**
- Identify at-risk clusters
- Send targeted content to each cluster

**Content Strategy:**
- Which clusters to produce content for?
- What genres are popular in each segment?

---

## Why This Works

Users naturally group into preference segments. K-Means finds these groups automatically!

People who rate Action movies high tend to also rate similar genres high. The clustering captures these natural groupings.

---

## Notes

- **Fixed clusters**: Always 5 groups
- **No scaling needed**: K-Means works fine with raw features
- **Fast**: Training and prediction are very fast
- **Interpretable**: Easy to explain which cluster a user belongs to
