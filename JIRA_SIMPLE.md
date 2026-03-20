# JIRA Board - Movie Recommendation System

**Status**: ✅ Complete (Ready for Submission)

---

## Board Structure

```
CORE PROJECT BACKEND
├── Data Loading & Configuration
├── API Setup (FastAPI)
└── Model Management

CORE PROJECT FRONTEND
├── Frontend Server Setup
├── Navigation & Styling
└── Shared Components

CLASSIFICATION FEATURE
├── Backend: Model + API Endpoint
└── Frontend: UI (index.html)

REGRESSION FEATURE
├── Backend: Model + API Endpoint
└── Frontend: UI (regression.html)

CLUSTERING FEATURE
├── Backend: Model + API Endpoint
└── Frontend: UI (clustering.html)

RECOMMENDATION FEATURE
├── Backend: Model + API Endpoints
└── Frontend: UI (recommendation.html)
```

---

# 🏗️ CORE PROJECT BACKEND

### MRS-1: Data Loading & Configuration ✅
- **Status**: Done
- **Description**: Setup MovieLens dataset, DataLoader class, config files
- **Files**:
  - `backend/core/data_loader.py`
  - `backend/core/config.py`
  - `backend/data/raw/` (ratings.csv, movies.csv, etc.)
- **Deliverable**: DataLoader available to all features

### MRS-2: API Setup (FastAPI) ✅
- **Status**: Done
- **Description**: Create REST API server, setup CORS, response models
- **Files**:
  - `backend/api.py`
  - Response models (Pydantic)
- **Endpoints**: All 11 endpoints working
- **Port**: 8888

### MRS-3: Model Management ✅
- **Status**: Done
- **Description**: Load all models at startup, manage scalers
- **Files**:
  - Load logic in `api.py`
  - `Features/*/models/*.pkl` (saved models)
  - `Features/*/models/scaler.pkl` (saved scalers)
- **Deliverable**: All models cached and ready for inference

---

# 🎨 CORE PROJECT FRONTEND

### MRS-4: Frontend Server Setup ✅
- **Status**: Done
- **Description**: Create HTTP server for serving HTML files
- **Files**:
  - `frontend/server.py`
- **Port**: 3000

### MRS-5: Navigation & Styling ✅
- **Status**: Done
- **Description**: Create nav links between all 4 feature pages, consistent CSS
- **Files**:
  - Navigation in all 4 HTML files
  - Shared CSS gradient styling
- **Features**: Links between index.html ↔ regression.html ↔ clustering.html ↔ recommendation.html

### MRS-6: Startup Scripts ✅
- **Status**: Done
- **Description**: Scripts to launch both API and Frontend servers
- **Files**:
  - `start.py` (Python cross-platform)
  - `start.bat` (Windows)
  - `start.sh` (Unix/Mac)
- **Result**: Single command starts both servers

---

# 🎬 CLASSIFICATION FEATURE (Member 1)

## MRS-7: Classification Backend ✅
- **Status**: Done
- **Type**: Feature Implementation (Backend)
- **Assignee**: Member 1
- **Description**: Train genre classification model, expose API endpoint
- **Files**:
  - `backend/Features/Classification/train.py`
  - `backend/Features/Classification/models.py`
  - `backend/Features/Classification/models/svm_best.pkl`
  - `backend/Features/Classification/models/scaler.pkl`
- **Model**: SVM (90% accuracy)
- **API Endpoints**:
  - `POST /classify` - Raw feature input
  - `POST /analyze-user` - User ID input
- **Deliverable**: Predictions with confidence score

## MRS-8: Classification Frontend ✅
- **Status**: Done
- **Type**: Feature Implementation (Frontend)
- **Assignee**: Member 1 (or Frontend dev)
- **Description**: Create web UI for genre prediction
- **Files**:
  - `frontend/index.html`
- **Features**:
  - 42 input fields for genre preferences
  - Real user analysis form (input user ID)
  - Display prediction + confidence
  - Gradient purple styling
- **Result**: User can predict favorite genre via web form

---

# ⭐ REGRESSION FEATURE (Member 2)

## MRS-9: Regression Backend ✅
- **Status**: Done
- **Type**: Feature Implementation (Backend)
- **Assignee**: Member 2
- **Description**: Train rating prediction model, expose API endpoint
- **Files**:
  - `backend/Features/Regression/train.py`
  - `backend/Features/Regression/models.py`
  - `backend/Features/Regression/models/random_forest_best.pkl`
  - `backend/Features/Regression/models/scaler.pkl`
- **Model**: RandomForest (RMSE 0.85)
- **API Endpoints**:
  - `POST /predict-rating` - Raw 23 features
  - `POST /predict-rating-user-movie` - User ID + Movie ID (auto-calculates features)
- **Deliverable**: Predicted rating (0-5 scale)

## MRS-10: Regression Frontend ✅
- **Status**: Done
- **Type**: Feature Implementation (Frontend)
- **Assignee**: Member 2 (or Frontend dev)
- **Description**: Create web UI for rating prediction
- **Files**:
  - `frontend/regression.html`
- **Features**:
  - User ID input
  - Movie ID input
  - Display predicted rating (numeric + stars)
  - Show user average + movie average
  - Responsive design
- **Result**: User can predict movie rating via web form

---

# 👥 CLUSTERING FEATURE (Member 3)

## MRS-11: Clustering Backend ✅
- **Status**: Done
- **Type**: Feature Implementation (Backend)
- **Assignee**: Member 3
- **Description**: Train user clustering model, expose API endpoint
- **Files**:
  - `backend/Features/Clustering/train.py`
  - `backend/Features/Clustering/models.py`
  - `backend/Features/Clustering/models/kmeans_best.pkl`
  - `backend/Features/Clustering/models/scaler.pkl`
- **Model**: K-Means (5 clusters)
- **API Endpoints**:
  - `POST /cluster` - Raw 22 features
  - `POST /analyze-user-clustering` - User ID input
- **Deliverable**: Cluster assignment (0-4)

## MRS-12: Clustering Frontend ✅
- **Status**: Done
- **Type**: Feature Implementation (Frontend)
- **Assignee**: Member 3 (or Frontend dev)
- **Description**: Create web UI for user clustering
- **Files**:
  - `frontend/clustering.html`
- **Features**:
  - User ID input
  - Display cluster assignment
  - Show user preference summary
- **Result**: User can see which preference cluster they belong to

---

# 🎥 RECOMMENDATION FEATURE (Member 4)

## MRS-13: Recommendation Backend ✅
- **Status**: Done
- **Type**: Feature Implementation (Backend)
- **Assignee**: Member 4
- **Description**: Train recommendation models, expose API endpoints
- **Files**:
  - `backend/Features/Recommendation/train.py`
  - `backend/Features/Recommendation/models.py`
  - `backend/Features/Recommendation/models/collaborative_best.pkl` (94MB)
  - `backend/Features/Recommendation/models/content_best.pkl` (46MB)
  - `backend/Features/Recommendation/models/hybrid_best.pkl` (139MB)
- **Models**:
  - Collaborative Filtering (KNN on user vectors)
  - Content-Based Filtering (genre similarity)
  - Hybrid (60% collab + 40% content)
- **API Endpoints**:
  - `POST /recommend` - User ID + n_recommendations + algorithm
  - `GET /tasks/recommendation` - Model info
- **Deliverable**: List of movies with titles and IDs

## MRS-14: Recommendation Frontend ✅
- **Status**: Done
- **Type**: Feature Implementation (Frontend)
- **Assignee**: Member 4 (or Frontend dev)
- **Description**: Create web UI for recommendations
- **Files**:
  - `frontend/recommendation.html`
- **Features**:
  - User ID input
  - Number of recommendations input
  - Algorithm selector (Collaborative / Content-Based / Hybrid)
  - Display movie titles with IDs
  - Show recommendation rank
  - Card-based layout
- **Result**: User can get personalized movie recommendations

---

# 📚 DOCUMENTATION & SUBMISSION

### MRS-15: CRISP-DM Documentation ✅
- **File**: `CRISP-DM.md`
- **Status**: Done
- **Content**: 6 phases of project (Business → Deployment)

### MRS-16: Member Assignments ✅
- **File**: `MEMBER_ASSIGNMENTS.md`
- **Status**: Done
- **Content**: Who did what

### MRS-17: Technical README ✅
- **File**: `README.md`
- **Status**: Done
- **Content**: Project overview, architecture, setup

### MRS-18: Startup Guide ✅
- **File**: `STARTUP.md`
- **Status**: Done
- **Content**: Quick start (3 steps)

### MRS-19: GitHub & Submission ⏳
- **Status**: In Progress
- **Tasks**:
  - Push to GitHub
  - Add team members as collaborators
  - Create GitHub Projects board
  - Final check before submission

---

# 👥 Team Breakdown

| Member | Role | Features | API Endpoints | Status |
|--------|------|----------|---------------|--------|
| **Member 1** | Classification | Model + API + UI | `/analyze-user`, `/classify` | ✅ |
| **Member 2** | Regression | Model + API + UI | `/predict-rating`, `/predict-rating-user-movie` | ✅ |
| **Member 3** | Clustering | Model + API + UI | `/cluster`, `/analyze-user-clustering` | ✅ |
| **Member 4** | Recommendation | Model + API + UI | `/recommend`, `/tasks/recommendation` | ✅ |
| **Tech Lead** | Infrastructure | Backend/Frontend/Docs | All core setup | ✅ |

---

# 📊 Deliverables Checklist

## Backend
- ✅ MRS-1: Data Loading
- ✅ MRS-2: API Server
- ✅ MRS-3: Model Management
- ✅ MRS-7: Classification Model + Endpoint
- ✅ MRS-9: Regression Model + Endpoint
- ✅ MRS-11: Clustering Model + Endpoint
- ✅ MRS-13: Recommendation Models + Endpoints

## Frontend
- ✅ MRS-4: Frontend Server
- ✅ MRS-5: Navigation & Styling
- ✅ MRS-6: Startup Scripts
- ✅ MRS-8: Classification UI
- ✅ MRS-10: Regression UI
- ✅ MRS-12: Clustering UI
- ✅ MRS-14: Recommendation UI

## Documentation
- ✅ MRS-15: CRISP-DM.md
- ✅ MRS-16: MEMBER_ASSIGNMENTS.md
- ✅ MRS-17: README.md
- ✅ MRS-18: STARTUP.md
- ⏳ MRS-19: GitHub Push & Final Submission

---

# 🚀 Submission Readiness

```
✅ Code Complete
✅ Models Trained
✅ API Tested
✅ UI Tested
✅ Documentation Done
⏳ GitHub Push (in progress)
⏳ Final Submission (ready)
```

**Last Updated**: March 2026
