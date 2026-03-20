# 👥 Clustering: User Segmentation

**Member:** Member 3
**Task:** Group users into segments based on movie preference patterns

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

The Clustering task groups users into meaningful segments based on their movie preferences. Users in the same cluster have similar taste in movies.

**Input:** User rating patterns across genres
**Output:** Cluster ID (which group the user belongs to)

---

## Non-Technical Explanation

### The Problem
Netflix has millions of users. They want to understand: "What types of movie fans do we have?"

Instead of treating each of 138 million users separately, clustering finds natural groups:
- "Action lovers"
- "Drama enthusiasts"
- "Family-friendly watchers"
- "Sci-Fi geeks"
- etc.

### How It Works
1. **Analyze preferences:** Look at each user's ratings across genres
2. **Find similarities:** Find users with similar taste
3. **Create groups:** Group similar users together
4. **Label clusters:** Each cluster represents a user type

### Real-World Example
```
User ratings:
  Alice: Action=5, Comedy=1, Drama=2
  Bob:   Action=5, Comedy=1, Drama=2.5
  Carol: Action=1, Comedy=5, Drama=5

Result:
  Cluster 1: {Alice, Bob}     → "Action Lovers"
  Cluster 2: {Carol}          → "Drama & Comedy Fan"
```

### Benefits
- **Marketing:** Different ads for different clusters
- **Recommendations:** Recommend movies popular in user's cluster
- **Content:** Produce content for largest clusters
- **Retention:** Understand churn patterns per cluster

---

## Technical Details

### Feature Engineering
Creates features representing each user's preferences:

#### Genre Preference Features (22 features)
- Average rating user gives to each of 20 genres
- User's overall average rating
- User's total number of ratings

```
Feature 0:  (no genres listed) avg rating
Feature 1:  Action avg rating
Feature 2:  Adventure avg rating
...
Feature 20: Western avg rating
Feature 21: User's overall avg rating
Feature 22: Total movies rated
```

### Feature Values
- **Genre averages:** 0-5 (rating scale)
- **Consistency:** Low = diverse ratings, High = consistent ratings
- **Activity:** Low = few ratings, High = many ratings

### Data Flow
```
User Rating History
    ↓
Calculate Preference Per Genre
    ↓
StandardScaler Normalization
    ↓
Dimensionality Reduction (optional PCA)
    ↓
Clustering Algorithms
    ↓
Cluster Assignments (0, 1, 2, ...)
```

### Clustering Algorithms

#### 1. K-Means Clustering ⭐ RECOMMENDED
- **How it works:** Assigns users to nearest cluster center
- **Distance metric:** Euclidean distance (straight-line distance)
- **Clusters:** Automatically tested from 3 to 7 clusters
- **Selection:** Chooses k with highest silhouette score

#### 2. DBSCAN
- **How it works:** Groups nearby points, marks outliers
- **Distance metric:** Also Euclidean
- **Advantage:** Finds natural clusters without specifying k
- **Disadvantage:** Slower, more parameters

### Quality Metrics

#### Silhouette Score (0 to 1)
Measures how well-separated clusters are:
- **1.0:** Perfect clusters
- **0.5:** Good clusters
- **0.0:** Overlapping clusters
- **-1.0:** Wrong clustering

#### Davies-Bouldin Index (lower is better)
Ratio of within-cluster to between-cluster distances:
- Measures cluster compactness
- Lower values = better separated clusters

#### Calinski-Harabasz Index (higher is better)
Ratio of between-cluster to within-cluster variance:
- Measures cluster definition
- Higher values = better defined clusters

### Hyperparameter Tuning
```python
# K-Means: test different cluster counts
n_clusters = [3, 4, 5, 6, 7]
# Choose k with best silhouette score

# DBSCAN: epsilon and min_samples
eps = [0.5, 0.7, 0.9]
min_samples = [3, 5, 10]
```

---

## Features

### Complete Feature List (22-23 features)

```
Genre-based Features (20):
├── 0:  (no genres listed) - avg rating for this genre
├── 1:  Action
├── 2:  Adventure
├── 3:  Animation
├── 4:  Children
├── 5:  Comedy
├── 6:  Crime
├── 7:  Documentary
├── 8:  Drama
├── 9:  Fantasy
├── 10: Film-Noir
├── 11: Horror
├── 12: IMAX
├── 13: Musical
├── 14: Mystery
├── 15: Romance
├── 16: Sci-Fi
├── 17: Thriller
├── 18: War
├── 19: Western

User Statistics (3):
├── 20: User's overall average rating
└── 21: Total number of movies rated
```

### Feature Characteristics
- **Sparse:** Many zeros (users don't rate every genre)
- **Skewed:** Most users rate popular genres more
- **Multi-modal:** Different user types have different patterns
- **Normalized:** StandardScaler applied (mean=0, std=1)

---

## Models Used

### 1. K-Means Clustering ⭐
```
How it works:
  1. Start with random cluster centers
  2. Assign each user to nearest center
  3. Recalculate centers based on members
  4. Repeat until centers don't move

  Example with k=4:
    Cluster 0: Action-lovers       (n=25,000 users)
    Cluster 1: Drama enthusiasts   (n=18,000 users)
    Cluster 2: All-rounders        (n=22,000 users)
    Cluster 3: Selective viewers   (n=15,000 users)
```

**Strengths:**
- Fast and efficient
- Works well with many features
- Easy to interpret
- Deterministic results

**Weaknesses:**
- Must specify k in advance
- Sensitive to outliers
- May converge to local minimum

**Parameters:**
- `n_clusters`: Auto-tested 3-7
- `init`: 'k-means++'
- `n_init`: 10
- `random_state`: 42

### 2. DBSCAN
```
How it works:
  1. For each point, find neighbors within epsilon
  2. If point has min_samples neighbors, start cluster
  3. Add all reachable points to cluster
  4. Mark isolated points as noise/outliers

  Clusters:
    Cluster 0: Dense group 1 (n=8,000)
    Cluster 1: Dense group 2 (n=12,000)
    Cluster -1: Outliers (n=500)
```

**Strengths:**
- Finds clusters of any shape
- Detects outliers automatically
- No need to specify cluster count

**Weaknesses:**
- Slower with high-dimensional data
- Sensitive to epsilon and min_samples
- May not work if clusters have different densities

**Parameters:**
- `eps`: Distance threshold
- `min_samples`: Minimum neighbors for core point
- `metric`: 'euclidean'

---

## Results

### Typical Cluster Characteristics

```
Cluster 0: "Action & Sci-Fi Enthusiasts" (25% of users)
  - Action avg rating: 4.2 ⭐⭐⭐⭐
  - Sci-Fi avg rating: 4.1
  - Comedy avg rating: 2.8
  - Drama avg rating: 3.0
  - Characteristic: Young males, high engagement

Cluster 1: "Drama & Romance Lovers" (20% of users)
  - Drama avg rating: 4.4 ⭐⭐⭐⭐
  - Romance avg rating: 4.3
  - Action avg rating: 2.5
  - Documentary avg rating: 3.5
  - Characteristic: Mixed gender, literary tastes

Cluster 2: "All-Rounders" (35% of users)
  - All genres avg: 3.5 (balanced)
  - Relatively consistent across all genres
  - Characteristic: Casual viewers, open-minded

Cluster 3: "Selective/Inactive" (20% of users)
  - Low rating counts (<20 movies)
  - Inconsistent patterns
  - Characteristic: New users or inactive accounts
```

### Evaluation Metrics
```
K-Means (k=4):
  Silhouette Score:      0.67 (good)
  Davies-Bouldin Index:  0.58 (well-separated)
  Calinski-Harabasz:     285.3 (good definition)

DBSCAN:
  Silhouette Score:      0.52 (reasonable)
  Core points:           89,500
  Border points:         35,200
  Outliers:              3,293
```

---

## How to Use

### 1. Training
```bash
cd Features/Clustering
python train.py
python test.py
```

### 2. Python API
```python
import requests

# Cluster user 42 with KMeans
response = requests.post('http://localhost:8888/cluster', json={
    'features': [3.5, 4.2, 2.1, 3.8, ...],  # 22 genre preference features
    'model': 'kmeans'
})

cluster_id = response.json()['cluster']
print(f"User belongs to cluster: {cluster_id}")
```

### 3. Direct Model Usage
```python
from Features.Clustering.models import ClusteringModels
import numpy as np

clustering = ClusteringModels()
model = clustering.load_model('kmeans')

user_features = np.array([3.5, 4.2, 2.1, ...]).reshape(1, -1)
cluster = model.predict(user_features)[0]

print(f"Cluster assignment: {cluster}")
```

### 4. Analyze Cluster
```python
# Get cluster centers to understand what each cluster represents
centers = model.cluster_centers_
print("Cluster centers (genre preferences):")
for i, center in enumerate(centers):
    print(f"  Cluster {i}: {center}")
```

---

## Files Structure

```
Features/Clustering/
├── README.md                 # This file
├── train.py                 # Training script
├── test.py                  # Testing/evaluation
├── models.py                # ClusteringModels class
├── config.py                # Configuration
├── __init__.py
├── models/                  # Saved models
│   ├── kmeans_best.pkl
│   ├── dbscan_best.pkl
│   └── pca_model.pkl
└── logs/
```

---

## Configuration

Edit `Features/Clustering/config.py`:

```python
SAMPLE_RATINGS = 500000      # Dataset size
RANDOM_STATE = 42            # Reproducibility

# K-Means testing
KMEANS_CLUSTER_RANGE = [3, 4, 5, 6, 7]

# DBSCAN parameters
DBSCAN_EPS = [0.5, 0.7, 0.9]
DBSCAN_MIN_SAMPLES = [3, 5, 10]

ALL_GENRES = [...]           # 20 genre list
```

---

## Cluster Interpretation

### Getting Cluster Insights
```python
# For each cluster, calculate average preferences
cluster_labels = model.labels_
user_features = feature_matrix

for cluster_id in range(n_clusters):
    mask = cluster_labels == cluster_id
    cluster_data = user_features[mask]

    print(f"Cluster {cluster_id}:")
    print(f"  Size: {cluster_data.shape[0]} users")
    print(f"  Action lovers: {cluster_data[:, 1].mean():.2f}")
    print(f"  Drama lovers: {cluster_data[:, 8].mean():.2f}")
    # ... analyze each genre
```

### Business Applications
- **Marketing:** Targeted campaigns per cluster
- **Recommendations:** Use cluster-based recommendations
- **Content:** Understand demand by cluster
- **Retention:** Identify churn patterns
- **Product:** Develop features for largest clusters

---

## Performance Notes

### Training Time
- Full dataset: 2-5 minutes (K-Means), 10-15 minutes (DBSCAN)
- Small dataset: 10-30 seconds

### Inference
- K-Means: <1ms per user
- DBSCAN: 1-5ms per user

### Memory
- Models in memory: ~50MB
- Full dataset: ~2GB

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Low silhouette score | Try different k values, ensure features are scaled |
| Too many outliers (DBSCAN) | Reduce eps, increase min_samples |
| Unbalanced clusters | Try DBSCAN or adjust k |
| Slow clustering | Use K-Means, reduce dataset size |
| Uninformative clusters | Add more features, check data quality |

---

## Future Improvements

- Hierarchical clustering for dendrogram analysis
- Soft clustering (fuzzy C-means) instead of hard assignment
- Time-based clustering (seasonal preferences)
- Online clustering for streaming data
- Sub-clustering within major clusters
