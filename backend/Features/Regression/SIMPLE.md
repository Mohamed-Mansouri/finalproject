# Regression - Simplified Explanation

## Goal
**Predict the rating a user will give to a specific movie** (on a 0-5 scale).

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
- **Model**: Predicts rating (decimal: 1.0, 2.5, 3.7, etc.)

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
For each rating in the dataset:

**Features 1-3: User Statistics**
```
User average rating:
All movies user rated: [3, 4, 5, 3, 4]
→ Average = 4.0

User rating std deviation:
How consistent is the user? [3, 4, 5, 3, 4] → Std = 0.89

User movie count:
How many movies did user rate? → Count = 100
```

**Features 4-23: Genre Preferences (20 features)**
```
For each of 20 genres, calculate:
"What's the average rating this user gave to THIS genre?"

User's Action movie ratings: [4, 5, 4] → Average = 4.3
User's Comedy movie ratings: [2, 3, 2] → Average = 2.3
... (18 more genres)
```

### Step 4: Define Target (What to Predict)
```
The actual rating given for that movie
Example: User rated movie "Avatar" (Action) with 4.5 stars
→ Target = 4.5
```

### Step 5: Prepare Training Data
```
Features Matrix: 23 columns (3 user stats + 20 genres)
Target Vector: 1 column (actual rating)

Example:
Features: [4.0, 0.89, 100, 4.3, 2.3, ..., ]  → Target: 4.5
Features: [3.2, 1.1, 150, 3.1, 4.1, ..., ]   → Target: 3.2
```

---

## Algorithm to Use

### Best Choice: **Random Forest Regressor**

**Why Random Forest?**
- ✅ Simple, no tuning needed
- ✅ Fast prediction
- ✅ No scaling needed
- ✅ Handles data well
- ✅ Robust and reliable

**How it works:**
```
Random Forest makes many simple decision trees:

Tree 1: "If user_avg > 4.0, predict 4.2"
Tree 2: "If action_avg > 3.5, predict 4.5"
Tree 3: "If user_count > 100, predict 3.8"
...

Final prediction = Average of all trees
```

### Code (Super Simple)
```python
from sklearn.ensemble import RandomForestRegressor

# Train
model = RandomForestRegressor(n_estimators=50, max_depth=10)
model.fit(features, target_ratings)

# Predict
prediction = model.predict(new_user_movie_features)[0]
```

---

## Complete Pipeline

```
1. Load data (ratings.csv, movies.csv)
   ↓
2. Sample 50,000 rows
   ↓
3. For each rating:
   - Get user's average rating for each genre
   - Get user's overall average rating
   - Get user's std deviation
   - Get user's movie count
   ↓
4. Train Random Forest
   ↓
5. Save model
   ↓
DONE!
```

---

## File Structure

```
Regression/
├── train_simple.py         ← Run this to train
├── models/
│   └── random_forest_best.pkl  ← Saved model
├── SIMPLE.md               ← This file
└── config.py               ← Genre list
```

---

## Accuracy to Expect

- **RMSE**: ~0.85 (Root Mean Square Error)
- **What it means**: Predictions are within ±0.85 stars of actual rating

Example:
- Actual rating: 4.0 stars
- Predicted rating: 3.2 stars
- Error: 0.8 stars (acceptable!)

---

## Example Usage

**Input:**
- User ID: 5
- Movie ID: 42
- That movie's genres: ["Action", "Adventure"]

**Features created:**
```
User average rating: 3.8
User std deviation: 0.9
User count: 120
User's Action avg: 4.1
User's Adventure avg: 3.9
... (18 more genres, mostly 0 if user didn't watch)
```

**Model predicts:** 4.1 stars

**Output:**
```json
{
  "user_id": 5,
  "movie_id": 42,
  "predicted_rating": 4.1,
  "user_average": 3.8,
  "movie_average": 3.5
}
```

---

## Why This Works

Users have consistent rating patterns:
- If someone always rates Action movies 4-5 stars
- And this movie is Action
- Then we predict they'll give it 4-5 stars

The model learns these patterns from all training data!

---

## Notes

- **No scaling needed**: Random Forest doesn't need normalized data
- **Fast**: Prediction takes milliseconds
- **Robust**: Works even with missing genre data (defaults to 0)
