# 🚀 Project Startup Guide

## Project Structure

```
finalproject/
├── backend/                    # ML models, training, API
│   ├── Features/              # 4 ML tasks (Classification, Regression, Clustering, Recommendation)
│   ├── core/                  # Shared utilities
│   ├── api.py                 # REST API server
│   ├── data/                  # MovieLens dataset
│   ├── models/                # Trained model files
│   └── logs/                  # Training logs
│
├── frontend/                   # Web UI (separate frontend)
│   ├── index.html             # Classification UI
│   ├── regression.html        # Rating prediction UI
│   ├── clustering.html        # User clustering UI
│   ├── recommendation.html    # Movie recommendation UI
│   └── server.py              # Frontend HTTP server
│
├── run_api.py                  # Quick API launcher
├── STARTUP.md                  # This file
└── README.md                   # Project documentation
```

---

## Quick Start (3 Steps)

### Step 1: Start the API (Backend)
```bash
python run_api.py
```

This starts the REST API on `http://localhost:8888`

**In a new terminal window:**

### Step 2: Start the Frontend (Web App)
```bash
cd frontend
python server.py
```

This starts the web server on `http://localhost:3000`

### Step 3: Open in Browser
Visit: **http://localhost:3000**

---

## Available UIs

| Feature | URL | Purpose |
|---------|-----|---------|
| 🎬 **Classification** | `/index.html` | Predict user's favorite genre |
| ⭐ **Regression** | `/regression.html` | Predict movie rating |
| 👥 **Clustering** | `/clustering.html` | Segment users by preferences |
| 🎥 **Recommendation** | `/recommendation.html` | Get personalized recommendations |

---

## Training Models

Each feature can be retrained from scratch:

```bash
# Classification (Member 1)
cd backend/Features/Classification
python train.py
python test.py

# Regression (Member 2)
cd backend/Features/Regression
python train.py
python test.py

# Clustering (Member 3)
cd backend/Features/Clustering
python train.py
python test.py

# Recommendation (Member 4)
cd backend/Features/Recommendation
python train.py
python test.py
```

---

## API Endpoints

All endpoints require the API running on `http://localhost:8888`

### Classification
- `POST /classify` - Predict genre
- `POST /analyze-user` - Analyze real user and predict

### Regression
- `POST /predict-rating` - Predict movie rating
- `POST /predict-rating-user-movie` - Predict for user-movie pair

### Clustering
- `POST /cluster` - Assign to cluster
- `POST /analyze-user-clustering` - Analyze user cluster

### Recommendation
- `POST /recommend` - Get recommendations
- `GET /tasks/recommendation` - Get task info

**Interactive API docs:** http://localhost:8888/docs

---

## Stopping Services

Press `Ctrl+C` in each terminal to stop:
1. API server
2. Web app server

---

## Troubleshooting

### Port Already In Use
- API: Change port in `run_api.py` (default 8888)
- Frontend: Change port in `frontend/server.py` (default 3000)

### Models Not Found
Ensure you're in the correct directory when training:
```bash
cd backend/Features/[Feature_Name]
python train.py
```

### API Connection Error
Make sure:
1. API is running on `localhost:8888`
2. Web app is running on `localhost:3000`
3. Both are accessible in browser

---

## Next Steps

- ✅ Read [README.md](README.md) for technical overview
- ✅ Check feature READMEs in each `Features/[Task]/README.md`
- ✅ Review [MEMBER_ASSIGNMENTS.md](MEMBER_ASSIGNMENTS.md) for team breakdown

Enjoy! 🎉
