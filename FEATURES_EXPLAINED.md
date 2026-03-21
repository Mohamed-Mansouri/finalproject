# Features Explained - All 4 ML Functionalities

Complete breakdown of what features each functionality uses and why.

---

# 🎬 Classification: Predict User's Favorite Genre

## Goal
**Predict which genre the user watches MOST (their true favorite)**

## Output
```
Input: User ID
Output: Favorite Genre (e.g., "Drama", "Comedy", "Action")
```

## Features Used: 42 Total

### Features 1-40: Genre Features (20 genres × 2 each)

**For each of the 20 genres:**

#### Feature Type 1: Genre Average Rating
```
What it is:
  The average rating the user gave to movies in this genre

Example for Action:
  User rated Action movies: [4, 5, 4, 5, 3]
  Average = (4+5+4+5+3)/5 = 4.2

Feature value: 4.2
```

#### Feature Type 2: Genre Proportion
```
What it is:
  What percentage of user's total movies are from this genre

Example for Action:
  User watched 100 total movies
  20 were Action movies
  Proportion = 20/100 = 0.20 (20%)

Feature value: 0.20
```

**All 20 Genres:**
```
Action:
  ├─ Feature 1: Average rating for Action movies
  └─ Feature 2: Proportion of movies that are Action

Comedy:
  ├─ Feature 3: Average rating for Comedy movies
  └─ Feature 4: Proportion of movies that are Comedy

Drama:
  ├─ Feature 5: Average rating for Drama movies
  └─ Feature 6: Proportion of movies that are Drama

... (repeat for 17 more genres)
```

### Features 41-42: User Statistics

#### Feature 41: User Overall Average Rating
```
What it is:
  The average rating across ALL movies user watched

Example:
  User's 100 movies ratings: [3, 4, 5, 3, 4, ...]
  Overall average = 3.8/5.0

Feature value: 3.8
```

#### Feature 42: User Movie Count
```
What it is:
  How many total movies did the user rate?

Example:
  User has rated 100 movies

Feature value: 100
```

## Complete Feature Example

### User 1's Feature Vector (42 values)
```
Feature 1  (Action avg):              4.2
Feature 2  (Action prop):             0.20
Feature 3  (Comedy avg):              2.1
Feature 4  (Comedy prop):             0.15
Feature 5  (Drama avg):               3.5    ← HIGH!
Feature 6  (Drama prop):              0.53   ← HIGH!
Feature 7  (Romance avg):             4.17
Feature 8  (Romance prop):            0.18
Feature 9  (Adventure avg):           3.73
Feature 10 (Adventure prop):          0.11
... (32 more features for remaining genres)
Feature 41 (Overall avg):             3.81
Feature 42 (Movie count):             100

Result: Model predicts → "DRAMA" (because Features 5 & 6 are highest)
```

## Why These Features Work

```
Drama has:
  - Highest average rating (3.5) → User likes Drama movies quality-wise
  - Highest proportion (0.53)    → User watches Drama a LOT (53 of 100 movies)

This combination screams: "Drama is my favorite!"
```

## Models & Accuracy

| Model | Accuracy | Speed |
|-------|----------|-------|
| Random Forest | 100% | Fast |
| KNN | 60% | Slow |
| SVM | 59% | Medium |

---

# ⭐ Regression: Predict Movie Rating

## Goal
**Predict what rating a user will give to a specific movie (0-5 scale)**

## Output
```
Input: User ID + Movie ID
Output: Predicted Rating (e.g., 4.1/5.0)
```

## Features Used: 23 Total

### Features 1-3: User Statistics

#### Feature 1: User Overall Average Rating
```
What it is:
  Average rating across all movies user watched

Example:
  User's ratings: [3, 4, 5, 3, 4, ...]
  Average = 3.8

Why it matters:
  Generous raters tend to rate everything higher
  Harsh raters tend to rate everything lower
```

#### Feature 2: User Rating Standard Deviation
```
What it is:
  How much does user's rating vary?

Example A (Consistent user):
  Ratings: [4, 4, 4, 4, 4]
  Std Dev = 0.0 (always rates 4)

Example B (Variable user):
  Ratings: [1, 2, 4, 5, 5]
  Std Dev = 1.5 (varies a lot)

Why it matters:
  Consistent users = predictable
  Variable users = less predictable
```

#### Feature 3: User Movie Count
```
What it is:
  How many movies has user rated?

Example:
  User rated 100 movies

Why it matters:
  More data = more reliable predictions
  New users (few ratings) = less reliable
```

### Features 4-23: Genre Preferences (20 genres)

#### Feature 4-23: User's Average Rating Per Genre
```
What it is:
  For each genre, what's the average rating user gave to that genre?

Example for Action:
  User's Action movie ratings: [4, 5, 4, 5, 3]
  Action average = 4.2

Example for Comedy:
  User's Comedy movie ratings: [2, 3, 2, 2]
  Comedy average = 2.25

Why it matters:
  User prefers Action (4.2) over Comedy (2.25)
  So Action movie prediction should be higher than Comedy movie
```

**All 20 Genres:**
```
Feature 4:  Action average rating
Feature 5:  Comedy average rating
Feature 6:  Drama average rating
Feature 7:  Romance average rating
... (16 more genre averages)
Feature 23: Western average rating
```

## Complete Feature Example

### Predicting Rating for User 1, Movie 42 (Action movie)
```
Feature 1  (User overall avg):        3.8
Feature 2  (User rating std dev):     0.9
Feature 3  (User movie count):        100
Feature 4  (Action avg):              4.2     ← Action = highest!
Feature 5  (Comedy avg):              2.1
Feature 6  (Drama avg):               3.5
Feature 7  (Romance avg):             4.17
... (16 more genre averages)

Model predicts → 4.1 stars

Because: Movie is Action, and user loves Action (4.2 avg)
```

## Why These Features Work

```
If predicting rating for Action movie:
  User's Action average (4.2) is strong indicator
  User's overall average (3.8) is baseline

Final prediction ≈ 4.1 (between baseline and Action-specific preference)
```

## Models & Accuracy

| Model | RMSE | Speed |
|-------|------|-------|
| Random Forest | 0.85 stars | Fast |
| Ridge | 0.92 stars | Very fast |
| Polynomial | 0.98 stars | Slow |

**RMSE = Average error (lower is better)**
- 0.85 RMSE means predictions off by ~1 star on average

---

# 👥 Clustering: Segment Similar Users

## Goal
**Group users into clusters based on their movie preferences**

## Output
```
Input: User ID
Output: Cluster (0, 1, 2, 3, or 4)
        Example: User 5 → Cluster 0 "Action Lovers"
```

## Features Used: 22 Total

### Features 1-20: Genre Preferences (20 genres)

#### Feature 1-20: User's Average Rating Per Genre
```
What it is:
  For each genre, average rating user gave to that genre

Example:
  User's Action movies avg:     4.2
  User's Comedy movies avg:     2.1
  User's Drama movies avg:      3.5
  ... (17 more genres)

Why it matters:
  Similar ratings = Similar tastes = Same cluster
  Different ratings = Different cluster
```

**All 20 Genres:**
```
Feature 1:  Action average rating
Feature 2:  Comedy average rating
Feature 3:  Drama average rating
Feature 4:  Romance average rating
... (16 more genre averages)
Feature 20: Western average rating
```

### Features 21-22: User Statistics

#### Feature 21: User Overall Average Rating
```
What it is:
  Average across all movies

Example:
  User 1: 3.8 (Lenient rater)
  User 2: 2.5 (Harsh rater)

Why it matters:
  Lenient users group together
  Harsh users group together
```

#### Feature 22: User Movie Count
```
What it is:
  How many movies user rated

Example:
  User 1: 100 movies
  User 2: 50 movies

Why it matters:
  Active users vs casual users form different clusters
```

## Complete Feature Example

### User Clustering
```
User 1 Features:
  Action avg:      4.2
  Comedy avg:      2.1
  Drama avg:       3.5
  ... (17 more)
  Overall avg:     3.8
  Movie count:     100
  → Cluster 0: "Drama/Action Lovers"

User 2 Features:
  Action avg:      3.1
  Comedy avg:      4.5
  Drama avg:       2.8
  ... (17 more)
  Overall avg:     3.2
  Movie count:     150
  → Cluster 1: "Comedy Fans"

User 3 Features:
  Action avg:      2.5
  Comedy avg:      3.2
  Drama avg:       1.5
  ... (17 more)
  Overall avg:     3.6
  Movie count:     80
  → Cluster 2: "Diverse/Casual"
```

## Cluster Interpretation

```
Cluster 0 (1,200 users): "Action/Thriller Lovers"
  - High action ratings (4.0+)
  - Moderate other genres
  - Moderate-high engagement (80+ movies)

Cluster 1 (850 users): "Comedy Fans"
  - High comedy ratings (4.0+)
  - Low action ratings (2.0)
  - High engagement (100+ movies)

Cluster 2 (950 users): "Drama Enthusiasts"
  - High drama ratings (3.5+)
  - Very high engagement (150+ movies)
  - Moderate overall average

Cluster 3 (1,100 users): "Balanced Viewers"
  - Similar ratings across all genres (3.0-3.5)
  - Like everything equally

Cluster 4 (900 users): "Niche/Indie Fans"
  - Unique preference patterns
  - Low mainstream genre ratings
  - Specific taste for foreign/indie films
```

## Models & Accuracy

| Model | Metric | Value |
|-------|--------|-------|
| K-Means | Silhouette Score | 0.52 |
| | Number of Clusters | 5 |

**Silhouette Score: 0.52 (0=bad, 1=perfect)**
- 0.52 = Reasonable clustering (users fairly separated)

---

# 🎥 Recommendation: Suggest Movies

## Goal
**Recommend movies user will probably enjoy**

## Output
```
Input: User ID, number of recommendations, algorithm
Output: List of movie IDs with titles
        Example: [42: "Avatar", 89: "Inception", 156: "The Matrix"]
```

## Features Used: 2 Types of Matrices

### Feature Type 1: User-Item Matrix

```
What it is:
  A table showing: "User X rated Movie Y with score Z"

Format:
                Movie1  Movie2  Movie3  Movie4  Movie5
  User 1        4.0     5.0     0       3.0     2.0
  User 2        0       4.0     5.0     0       1.0
  User 3        3.0     0       3.5     4.0     0
  User 4        0       0       0       5.0     4.0
  User 5        2.0     3.0     0       4.0     3.5

  0 = User hasn't rated this movie yet
  Other numbers = User's rating
```

**Size: [Number of Users] × [Number of Movies]**
```
Example: 5,000 users × 10,000 movies = 50 million data points
```

**Why it matters (Collaborative Filtering):**
```
If User 1 and User 5 both rated similarly:
  User 1: Movie1=4.0, Movie2=5.0, Movie3=0
  User 5: Movie1=2.0, Movie2=3.0, Movie3=0

They have similar taste! So:
  User 5 gave Movie4=4.0 (high)
  → Recommend Movie4 to User 1

Logic: "Similar users like similar movies"
```

### Feature Type 2: Movie-Genre Matrix

```
What it is:
  A table showing: "Movie X has Genre Y"

Format:
              Action  Comedy  Drama  Romance  Sci-Fi  ... (20 genres)
  Avatar        1       0       0       0       1      ...
  Inception     1       0       0       0       1      ...
  Toy Story     0       1       0       0       0      ...
  Titanic       0       0       1       1       0      ...
  The Matrix    1       0       0       0       1      ...

  1 = Movie has this genre
  0 = Movie doesn't have this genre
```

**Size: [Number of Movies] × [Number of Genres]**
```
Example: 10,000 movies × 20 genres
```

**Why it matters (Content-Based Filtering):**
```
If User rated Avatar (Action, Sci-Fi) highly:
  Look for similar movies
  Find: Inception (Action, Sci-Fi) - similar genres!

→ Recommend Inception to User

Logic: "If you like this movie, try similar movies"
```

## Complete Feature Example

### Recommending for User 5

**Step 1: Collaborative Filtering**
```
Find similar users to User 5:
  User 1 similarity: 0.85 (very similar taste)
  User 3 similarity: 0.72 (somewhat similar)
  User 8 similarity: 0.68 (somewhat similar)

Movies User 5 hasn't rated but User 1 rated highly:
  Movie 42: Avatar (User 1 rated 5.0)
  Movie 89: Inception (User 1 rated 4.0)
  Movie 156: The Matrix (User 1 rated 4.5)
```

**Step 2: Content-Based Filtering**
```
User 5 rated highly:
  Avatar (genres: Action, Sci-Fi)

Find similar movies:
  Inception (genres: Action, Sci-Fi) - 95% similar!
  Dune (genres: Action, Sci-Fi, Drama) - 90% similar!
  Blade Runner (genres: Action, Sci-Fi) - 95% similar!
```

**Step 3: Hybrid (Combine Both)**
```
Collaborative recommendations (60% weight):
  [42: Avatar, 89: Inception, 156: The Matrix, ...]

Content-based recommendations (40% weight):
  [42: Avatar, 324: Dune, 425: Avatar 2, ...]

Merge and rank:
  1. Avatar (appears in both)      → High score
  2. Inception (high in collab)    → High score
  3. Dune (high in content)        → High score
  4. The Matrix (high in collab)   → Medium-high score
  5. Avatar 2 (in content)         → Medium score
```

## Models & Accuracy

| Model | Method | Accuracy |
|-------|--------|----------|
| Collaborative | SVD + KNN | Good for active users |
| Content-Based | Genre Similarity | Good for new users |
| Hybrid | Both Combined | BEST overall |

**Why Hybrid is Best:**
- ✅ Discovers unexpected recommendations (collaborative)
- ✅ Personalizes to user taste (content-based)
- ✅ Works for new users (content-based part)
- ✅ Diverse recommendations (balanced approach)

---

# Summary: All Features by Functionality

## Classification (42 features)
```
20 genres × 2 (avg rating + proportion) = 40
2 user stats (overall avg + count)       = 2
TOTAL = 42 features
```

## Regression (23 features)
```
3 user stats (avg + std dev + count)     = 3
20 genres (average rating per genre)     = 20
TOTAL = 23 features
```

## Clustering (22 features)
```
20 genres (average rating per genre)     = 20
2 user stats (overall avg + count)       = 2
TOTAL = 22 features
```

## Recommendation (2 matrices)
```
User-Item Matrix (users × movies)        = 1
Movie-Genre Matrix (movies × genres)     = 1
TOTAL = 2 matrices (not traditional features)
```

---

# Feature Engineering Philosophy

> **Features = Questions you ask about the user**

```
Classification asks:
  "Which genres does this user prefer?"

Regression asks:
  "How much will this user like this movie?"

Clustering asks:
  "Which group of users is this person similar to?"

Recommendation asks:
  "Which movies are similar to what this user liked?"
```

All answers come from the **SAME DATA**:
- User ratings
- Movie genres
- User watching behavior

But **different features highlight different patterns**!

---

**Created**: March 2026
**Purpose**: Understand features for all 4 ML functionalities
