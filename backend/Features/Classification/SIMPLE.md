# Classification - Simplified Explanation

## Goal
**Predict a user's favorite movie genre** based on what they've rated before.

---

## Data Needed

### Input Data:
1. **ratings.csv** - User ratings
   - userId: Which user
   - movieId: Which movie
   - rating: Score (1-5 stars)

2. **movies.csv** - Movie info
   - movieId: Matches above
   - genres: Movie genres (e.g., "Action|Adventure")

### Output:
- **Model**: Learns which genre each user prefers

---

## Data Preparation (Steps)

### Step 1: Load Data
```python
Load ratings.csv and movies.csv
Take a sample (e.g., 50,000 rows for speed)
```

### Step 2: Merge Data
```python
Combine ratings with movie genres
Now each rating knows: user, movie, rating, genres
```

### Step 3: Create Features
For each user, calculate:

**Feature 1-20**: Average rating for each genre
```
If user rated 5 Action movies with ratings [4, 5, 3, 4, 5]
→ Action feature = 4.2 (average)

If user never rated Comedy movies
→ Comedy feature = 0 (no data)
```

**Feature 21**: User's overall average rating
```
All 100 movies user rated: [3, 4, 5, 3, 4, ...]
→ User average = 3.8
```

**Feature 22**: How many movies user rated
```
User rated 100 movies
→ User count = 100
```

### Step 4: Define Target (What to Predict)
For each user, find: **Which genre did they watch the most?**
```
User watched:
- Action: 30 movies
- Comedy: 15 movies
- Drama: 10 movies
→ Target = Action (most watched)
```

### Step 5: Prepare Training Data
```
Features Matrix: 22 columns (20 genres + avg + count)
Target Vector: 1 column (favorite genre)

Example:
Features: [4.2, 2.1, 3.5, ..., 3.8, 100]  → Target: Action
Features: [2.1, 4.5, 2.8, ..., 3.2, 150]  → Target: Comedy
```

---

## Algorithm to Use

### Best Choice: **Decision Tree**

**Why Decision Tree?**
- ✅ Simple to understand
- ✅ Fast to train
- ✅ No scaling needed
- ✅ Works well with this data
- ✅ No hyperparameter tuning needed

**How it works:**
```
Decision Tree makes simple rules:

IF user_action_avg > 4.0 AND user_count > 50
  → Predict: Action
ELSE IF user_comedy_avg > 3.5
  → Predict: Comedy
ELSE
  → Predict: Drama
```

### Code (Super Simple)
```python
from sklearn.tree import DecisionTreeClassifier

# Train
model = DecisionTreeClassifier(max_depth=10)
model.fit(features, target)

# Predict
prediction = model.predict(new_user_features)
```

---

## Complete Pipeline

```
1. Load data (ratings.csv, movies.csv)
   ↓
2. Sample 50,000 rows
   ↓
3. Merge ratings with genres
   ↓
4. For each user:
   - Calculate 20 genre features
   - Calculate user average rating
   - Calculate user count
   - Find favorite genre
   ↓
5. Train Decision Tree
   ↓
6. Save model
   ↓
DONE!
```

---

## File Structure

```
Classification/
├── train_simple.py      ← Run this to train
├── models/
│   └── svm_best.pkl     ← Saved model
├── SIMPLE.md            ← This file
└── config.py            ← Genre list
```

---

## Accuracy to Expect

- **Training Accuracy**: ~75-80%
- **What it means**: Out of 100 users, correctly predicts favorite genre for 75-80 of them

---

## Example Usage

**Input:**
- User ID: 5
- User's rating history: 100+ movies rated

**Features created:**
```
Action avg: 4.1
Comedy avg: 2.3
Drama avg: 3.5
... (17 more genres)
User avg: 3.6
User count: 120
```

**Model predicts:** Action (because 4.1 is highest)

**Output:**
```json
{
  "user_id": 5,
  "predicted_genre": "Action",
  "confidence": 0.89
}
```

---

## Why This Works

Users tend to consistently rate certain genres higher. If someone always gives Action movies 4-5 stars and Comedy movies 2-3 stars, we can reliably predict they prefer Action.

The Decision Tree learns these patterns automatically!
