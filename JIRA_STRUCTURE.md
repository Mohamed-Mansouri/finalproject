# JIRA Project Structure - Movie Recommendation System

**Project Key**: `MRS` (Movie Recommendation System)
**Team Size**: 4 members
**Methodology**: CRISP-DM

---

## Overview

```
MRS Project
├── Epic: Project Setup & Infrastructure
├── Epic: Classification Feature (Member 1)
├── Epic: Regression Feature (Member 2)
├── Epic: Clustering Feature (Member 3)
├── Epic: Recommendation Feature (Member 4)
└── Epic: Integration & Deployment
```

---

# 🎯 EPIC 1: Project Setup & Infrastructure

## Tasks

| Task ID | Task Name | Type | Assignee | Points | Status |
|---------|-----------|------|----------|--------|--------|
| MRS-1 | Create GitHub repository | Task | Tech Lead | 2 | ✅ |
| MRS-2 | Setup project structure (backend/frontend) | Task | Tech Lead | 3 | ✅ |
| MRS-3 | Configure FastAPI backend | Task | Tech Lead | 3 | ✅ |
| MRS-4 | Setup data loader & configuration | Task | Tech Lead | 5 | ✅ |
| MRS-5 | Create frontend HTTP server | Task | Tech Lead | 2 | ✅ |
| MRS-6 | Setup startup scripts (start.py, start.bat, start.sh) | Task | Tech Lead | 3 | ✅ |
| MRS-7 | Configure CORS middleware for API | Task | Tech Lead | 2 | ✅ |
| MRS-8 | Create API response models (Pydantic) | Task | Tech Lead | 5 | ✅ |
| MRS-9 | Setup logging and error handling | Task | Tech Lead | 3 | In Progress |
| MRS-10 | Create project documentation (README, STARTUP.md, CRISP-DM.md) | Task | Tech Lead | 5 | In Progress |

---

# 🎬 EPIC 2: Classification Feature (Member 1)

## Story: Predict User's Favorite Movie Genre

**Description**: Build a system to predict a user's favorite genre based on their rating history

**Acceptance Criteria**:
- ✅ System can classify user into one of 20 genres
- ✅ Model accuracy >= 75%
- ✅ API endpoint `/analyze-user` working
- ✅ Web UI for genre prediction
- ✅ User can input any user ID and see prediction with confidence

---

## Subtasks

| Task ID | Task Name | Type | Points | Status | Dependency |
|---------|-----------|------|--------|--------|------------|
| **MRS-20** | **Data Preparation for Classification** | **Story** | **5** | ✅ | MRS-4 |
| MRS-21 | Load ratings and movies from MovieLens | Subtask | 2 | ✅ | MRS-20 |
| MRS-22 | Calculate genre preference features (20 genres × 2) | Subtask | 3 | ✅ | MRS-21 |
| MRS-23 | Add user statistics features (avg rating, count) | Subtask | 2 | ✅ | MRS-22 |
| MRS-24 | Handle missing/rare genres | Subtask | 2 | ✅ | MRS-23 |
| **MRS-25** | **Model Training for Classification** | **Story** | **8** | ✅ | MRS-20 |
| MRS-26 | Implement KNN classifier | Subtask | 3 | ✅ | MRS-25 |
| MRS-27 | Implement SVM classifier | Subtask | 3 | ✅ | MRS-25 |
| MRS-28 | Implement XGBoost classifier | Subtask | 3 | ✅ | MRS-25 |
| MRS-29 | Perform hyperparameter tuning with GridSearchCV | Subtask | 3 | ✅ | MRS-26, MRS-27, MRS-28 |
| MRS-30 | Use StratifiedShuffleSplit for train/test split | Subtask | 2 | ✅ | MRS-29 |
| MRS-31 | Save best model and scaler | Subtask | 2 | ✅ | MRS-30 |
| **MRS-32** | **Classification API Endpoints** | **Story** | **5** | ✅ | MRS-25 |
| MRS-33 | Create `/classify` endpoint (raw features) | Subtask | 2 | ✅ | MRS-32 |
| MRS-34 | Create `/analyze-user` endpoint (user ID input) | Subtask | 3 | ✅ | MRS-32 |
| MRS-35 | Load and cache models at startup | Subtask | 2 | ✅ | MRS-33, MRS-34 |
| MRS-36 | Load and use saved scaler | Subtask | 2 | ✅ | MRS-35 |
| **MRS-37** | **Classification Web UI** | **Story** | **5** | ✅ | MRS-32 |
| MRS-38 | Create `index.html` form | Subtask | 2 | ✅ | MRS-37 |
| MRS-39 | Add 42 input fields for genre preferences | Subtask | 2 | ✅ | MRS-38 |
| MRS-40 | Implement real user analysis form | Subtask | 2 | ✅ | MRS-38 |
| MRS-41 | Display prediction with confidence score | Subtask | 2 | ✅ | MRS-39, MRS-40 |
| MRS-42 | Style with gradient design | Subtask | 2 | ✅ | MRS-41 |
| **MRS-43** | **Testing & Documentation** | **Story** | **3** | In Progress | MRS-37 |
| MRS-44 | Write unit tests for feature engineering | Subtask | 2 | To Do | MRS-43 |
| MRS-45 | Create Classification README.md | Subtask | 2 | ✅ | MRS-43 |
| MRS-46 | Test with sample users | Subtask | 1 | ✅ | MRS-43 |

---

# ⭐ EPIC 3: Regression Feature (Member 2)

## Story: Predict Movie Rating for User-Movie Pair

**Description**: Build a system to predict what rating a user will give to a specific movie

**Acceptance Criteria**:
- ✅ Model can predict ratings on 0-5 scale
- ✅ RMSE < 1.0 (within 1 star)
- ✅ API endpoint `/predict-rating-user-movie` working
- ✅ Web UI accepts user ID and movie ID
- ✅ Shows predicted rating in stars and numeric format

---

## Subtasks

| Task ID | Task Name | Type | Points | Status | Dependency |
|---------|-----------|------|--------|--------|------------|
| **MRS-50** | **Data Preparation for Regression** | **Story** | **5** | ✅ | MRS-4 |
| MRS-51 | Load and merge ratings with movie genres | Subtask | 2 | ✅ | MRS-50 |
| MRS-52 | Engineer 23 regression features | Subtask | 3 | ✅ | MRS-51 |
| MRS-53 | Handle feature alignment (user × movie features) | Subtask | 2 | ✅ | MRS-52 |
| MRS-54 | Fix index mapping issues in feature matrix | Subtask | 2 | ✅ | MRS-53 |
| **MRS-55** | **Model Training for Regression** | **Story** | **8** | ✅ | MRS-50 |
| MRS-56 | Implement Ridge Regression | Subtask | 2 | ✅ | MRS-55 |
| MRS-57 | Implement Polynomial Regression | Subtask | 3 | ✅ | MRS-55 |
| MRS-58 | Implement RandomForest Regressor | Subtask | 3 | ✅ | MRS-55 |
| MRS-59 | Evaluate models with cross-validation | Subtask | 3 | ✅ | MRS-56, MRS-57, MRS-58 |
| MRS-60 | Compare RMSE and R² scores | Subtask | 2 | ✅ | MRS-59 |
| MRS-61 | Save best model and scaler | Subtask | 2 | ✅ | MRS-60 |
| **MRS-62** | **Regression API Endpoints** | **Story** | **5** | ✅ | MRS-55 |
| MRS-63 | Create `/predict-rating` endpoint (raw features) | Subtask | 2 | ✅ | MRS-62 |
| MRS-64 | Create `/predict-rating-user-movie` endpoint | Subtask | 3 | ✅ | MRS-62 |
| MRS-65 | Auto-calculate 23 features from user/movie data | Subtask | 3 | ✅ | MRS-64 |
| MRS-66 | Load saved scaler and apply normalization | Subtask | 2 | ✅ | MRS-65 |
| MRS-67 | Clamp predictions to valid 0-5 range | Subtask | 1 | ✅ | MRS-66 |
| **MRS-68** | **Regression Web UI** | **Story** | **5** | ✅ | MRS-62 |
| MRS-69 | Create `regression.html` form | Subtask | 2 | ✅ | MRS-68 |
| MRS-70 | Add user ID and movie ID inputs | Subtask | 1 | ✅ | MRS-69 |
| MRS-71 | Display predicted rating in numeric format | Subtask | 1 | ✅ | MRS-70 |
| MRS-72 | Display predicted rating as star rating | Subtask | 2 | ✅ | MRS-71 |
| MRS-73 | Show user average and movie average ratings | Subtask | 2 | ✅ | MRS-72 |
| MRS-74 | Style form and results | Subtask | 2 | ✅ | MRS-73 |
| **MRS-75** | **Testing & Documentation** | **Story** | **3** | In Progress | MRS-68 |
| MRS-76 | Test rating predictions for edge cases | Subtask | 2 | ✅ | MRS-75 |
| MRS-77 | Create Regression README.md | Subtask | 2 | ✅ | MRS-75 |
| MRS-78 | Verify feature calculation accuracy | Subtask | 2 | ✅ | MRS-75 |

---

# 👥 EPIC 4: Clustering Feature (Member 3)

## Story: Segment Users by Movie Preferences

**Description**: Build a system to group similar users based on their rating patterns

**Acceptance Criteria**:
- ✅ System can assign users to clusters
- ✅ K-Means and DBSCAN models trained
- ✅ API endpoint `/analyze-user-clustering` working
- ✅ Web UI accepts user ID and returns cluster
- ✅ Users in same cluster have similar preferences

---

## Subtasks

| Task ID | Task Name | Type | Points | Status | Dependency |
|---------|-----------|------|--------|--------|------------|
| **MRS-80** | **Data Preparation for Clustering** | **Story** | **5** | ✅ | MRS-4 |
| MRS-81 | Load ratings and genres | Subtask | 2 | ✅ | MRS-80 |
| MRS-82 | Calculate 22 clustering features (genre preferences) | Subtask | 3 | ✅ | MRS-81 |
| MRS-83 | Add user statistics features | Subtask | 2 | ✅ | MRS-82 |
| MRS-84 | Handle missing values | Subtask | 1 | ✅ | MRS-83 |
| **MRS-85** | **Model Training for Clustering** | **Story** | **8** | ✅ | MRS-80 |
| MRS-86 | Implement K-Means clustering | Subtask | 3 | ✅ | MRS-85 |
| MRS-87 | Optimize K value (elbow method) | Subtask | 2 | ✅ | MRS-86 |
| MRS-88 | Implement DBSCAN clustering | Subtask | 3 | ✅ | MRS-85 |
| MRS-89 | Evaluate cluster quality (silhouette score) | Subtask | 2 | ✅ | MRS-86, MRS-88 |
| MRS-90 | Save both K-Means and DBSCAN models | Subtask | 2 | ✅ | MRS-89 |
| **MRS-91** | **Clustering API Endpoints** | **Story** | **5** | ✅ | MRS-85 |
| MRS-92 | Create `/cluster` endpoint (raw features) | Subtask | 2 | ✅ | MRS-91 |
| MRS-93 | Create `/analyze-user-clustering` endpoint | Subtask | 3 | ✅ | MRS-91 |
| MRS-94 | Load saved scaler | Subtask | 1 | ✅ | MRS-93 |
| MRS-95 | Return cluster assignment | Subtask | 1 | ✅ | MRS-94 |
| **MRS-96** | **Clustering Web UI** | **Story** | **4** | ✅ | MRS-91 |
| MRS-97 | Create `clustering.html` form | Subtask | 2 | ✅ | MRS-96 |
| MRS-98 | Add user ID input | Subtask | 1 | ✅ | MRS-97 |
| MRS-99 | Display cluster assignment result | Subtask | 2 | ✅ | MRS-98 |
| MRS-100 | Style form and results | Subtask | 2 | ✅ | MRS-99 |
| **MRS-101** | **Testing & Documentation** | **Story** | **3** | In Progress | MRS-96 |
| MRS-102 | Verify users in same cluster are similar | Subtask | 2 | ✅ | MRS-101 |
| MRS-103 | Create Clustering README.md | Subtask | 2 | ✅ | MRS-101 |
| MRS-104 | Test cluster interpretation | Subtask | 1 | ✅ | MRS-101 |

---

# 🎥 EPIC 5: Recommendation Feature (Member 4)

## Story: Recommend Movies Based on User Preferences

**Description**: Build a hybrid recommendation system using collaborative and content-based filtering

**Acceptance Criteria**:
- ✅ System recommends movies with real titles
- ✅ Three algorithms: Collaborative, Content-based, Hybrid
- ✅ API endpoint `/recommend` working
- ✅ Web UI accepts user ID and number of recommendations
- ✅ Returns movie titles, not just IDs

---

## Subtasks

| Task ID | Task Name | Type | Points | Status | Dependency |
|---------|-----------|------|--------|--------|------------|
| **MRS-110** | **Data Preparation for Recommendation** | **Story** | **5** | ✅ | MRS-4 |
| MRS-111 | Build user-item rating matrix | Subtask | 3 | ✅ | MRS-110 |
| MRS-112 | Create movie-genre content features | Subtask | 2 | ✅ | MRS-111 |
| MRS-113 | Handle sparse matrix efficiently | Subtask | 2 | ✅ | MRS-112 |
| **MRS-114** | **Model Training for Recommendation** | **Story** | **10** | ✅ | MRS-110 |
| MRS-115 | Implement Collaborative Filtering with SVD | Subtask | 4 | ✅ | MRS-114 |
| MRS-116 | Train KNN on reduced user vectors | Subtask | 2 | ✅ | MRS-115 |
| MRS-117 | Implement Content-Based Filtering | Subtask | 3 | ✅ | MRS-114 |
| MRS-118 | Compute cosine similarity matrix | Subtask | 2 | ✅ | MRS-117 |
| MRS-119 | Implement Hybrid approach (combine both) | Subtask | 3 | ✅ | MRS-116, MRS-118 |
| MRS-120 | Save all three models | Subtask | 2 | ✅ | MRS-119 |
| **MRS-121** | **Recommendation API Endpoints** | **Story** | **8** | ✅ | MRS-114 |
| MRS-122 | Create `/recommend` endpoint | Subtask | 3 | ✅ | MRS-121 |
| MRS-123 | Map user ID to training indices | Subtask | 2 | ✅ | MRS-122 |
| MRS-124 | Return movie IDs with titles | Subtask | 2 | ✅ | MRS-122 |
| MRS-125 | Support all three algorithms (collab, content, hybrid) | Subtask | 2 | ✅ | MRS-122 |
| MRS-126 | Create `/tasks/recommendation` info endpoint | Subtask | 1 | ✅ | MRS-121 |
| **MRS-127** | **Recommendation Web UI** | **Story** | **5** | ✅ | MRS-121 |
| MRS-128 | Create `recommendation.html` form | Subtask | 2 | ✅ | MRS-127 |
| MRS-129 | Add user ID input | Subtask | 1 | ✅ | MRS-128 |
| MRS-130 | Add number of recommendations input | Subtask | 1 | ✅ | MRS-128 |
| MRS-131 | Add algorithm selector (3 radio buttons) | Subtask | 2 | ✅ | MRS-130 |
| MRS-132 | Display recommendations with movie titles | Subtask | 2 | ✅ | MRS-131 |
| MRS-133 | Show movie ID and recommendation rank | Subtask | 2 | ✅ | MRS-132 |
| MRS-134 | Style results in grid/card layout | Subtask | 2 | ✅ | MRS-133 |
| **MRS-135** | **Testing & Documentation** | **Story** | **3** | In Progress | MRS-127 |
| MRS-136 | Test collaborative recommendations | Subtask | 2 | ✅ | MRS-135 |
| MRS-137 | Test content-based recommendations | Subtask | 2 | ✅ | MRS-135 |
| MRS-138 | Verify hybrid combines both approaches | Subtask | 2 | ✅ | MRS-135 |
| MRS-139 | Create Recommendation README.md | Subtask | 2 | ✅ | MRS-135 |

---

# 🔗 EPIC 6: Integration & Deployment

## Story: Integrate All Components & Deploy System

**Acceptance Criteria**:
- ✅ All 4 ML features working together
- ✅ Navigation between all 4 UIs
- ✅ API serves all endpoints
- ✅ Startup scripts launch both servers
- ✅ Project documented for submission

---

## Subtasks

| Task ID | Task Name | Type | Points | Status | Dependency |
|---------|-----------|------|--------|--------|------------|
| **MRS-150** | **Frontend Integration** | **Story** | **3** | ✅ | MRS-42, MRS-74, MRS-100, MRS-134 |
| MRS-151 | Create navigation links between all 4 UIs | Subtask | 2 | ✅ | MRS-150 |
| MRS-152 | Ensure consistent styling across all pages | Subtask | 2 | ✅ | MRS-151 |
| MRS-153 | Test all forms submit correctly | Subtask | 2 | ✅ | MRS-151 |
| **MRS-154** | **API Integration & Testing** | **Story** | **5** | ✅ | MRS-36, MRS-66, MRS-95, MRS-126 |
| MRS-155 | Verify all endpoints respond correctly | Subtask | 3 | ✅ | MRS-154 |
| MRS-156 | Load all models at startup | Subtask | 2 | ✅ | MRS-155 |
| MRS-157 | Load all scalers at startup | Subtask | 2 | ✅ | MRS-156 |
| MRS-158 | Test with sample data | Subtask | 2 | ✅ | MRS-157 |
| **MRS-159** | **Startup Scripts** | **Story** | **3** | ✅ | MRS-6 |
| MRS-160 | Test `start.py` (cross-platform) | Subtask | 2 | ✅ | MRS-159 |
| MRS-161 | Test `start.bat` (Windows) | Subtask | 1 | ✅ | MRS-159 |
| MRS-162 | Test `start.sh` (Unix/Mac) | Subtask | 1 | ✅ | MRS-159 |
| **MRS-163** | **GitHub Setup** | **Story** | **5** | In Progress | MRS-1 |
| MRS-164 | Create `.gitignore` for large files | Subtask | 1 | ✅ | MRS-163 |
| MRS-165 | Push project to GitHub | Subtask | 2 | In Progress | MRS-164 |
| MRS-166 | Add team members as collaborators | Subtask | 1 | To Do | MRS-165 |
| MRS-167 | Create GitHub README.md | Subtask | 2 | In Progress | MRS-165 |
| **MRS-168** | **Documentation & Submission** | **Story** | **8** | In Progress | MRS-154 |
| MRS-169 | Complete CRISP-DM.md documentation | Subtask | 3 | ✅ | MRS-168 |
| MRS-170 | Create MEMBER_ASSIGNMENTS.md | Subtask | 2 | To Do | MRS-168 |
| MRS-171 | Create JIRA_STRUCTURE.md (this file) | Subtask | 2 | ✅ | MRS-168 |
| MRS-172 | Write technical README.md | Subtask | 3 | In Progress | MRS-168 |
| MRS-173 | Create API documentation | Subtask | 3 | In Progress | MRS-168 |
| MRS-174 | Prepare final submission package | Subtask | 2 | To Do | MRS-172 |

---

# 📊 Summary Dashboard

## Velocity & Progress

```
Total Story Points: ~150
Completed: ~130 (87%)
In Progress: ~15 (10%)
To Do: ~5 (3%)

Sprint Burndown:
Week 1: MRS-1 to MRS-50 (Setup + Data Prep)
Week 2: MRS-20 to MRS-114 (Model Training)
Week 3: MRS-32 to MRS-135 (API + UI)
Week 4: MRS-150 to MRS-174 (Integration + Submission)
```

## Team Distribution

| Member | Epic | Tasks | Points |
|--------|------|-------|--------|
| Member 1 | Classification | MRS-20 to MRS-46 | ~35 |
| Member 2 | Regression | MRS-50 to MRS-78 | ~35 |
| Member 3 | Clustering | MRS-80 to MRS-104 | ~30 |
| Member 4 | Recommendation | MRS-110 to MRS-139 | ~35 |
| Tech Lead | Infrastructure + Integration | MRS-1 to MRS-10, MRS-150 to MRS-174 | ~20 |

---

# 🎯 How to Create These in JIRA

## Step 1: Create Project
1. Go to **JIRA** → **Projects** → **Create project**
2. Name: `Movie Recommendation System`
3. Key: `MRS`
4. Template: Scrum or Kanban

## Step 2: Create Epic
1. Click **Create Issue**
2. Issue Type: **Epic**
3. Name: "Project Setup & Infrastructure"
4. Fill in description from above

## Step 3: Create Stories
1. Click **Create Issue**
2. Issue Type: **Story**
3. Epic Link: Select the epic
4. Assignee: Assign to team member

## Step 4: Create Subtasks
1. Open the story
2. Click **Create Subtask**
3. Add subtasks with story points

## Step 5: Link Dependencies
1. Open task
2. **Link Issue** → Add "Blocked by" or "Depends on"

---

# 📋 Recommended Workflow

```
To Do → In Progress → In Review → Done

Code Review Checklist:
☑ Code follows style guide
☑ Tests pass
☑ Documentation updated
☑ No hardcoded values
☑ Approved by team
```

---

**Generated**: March 2026
**Last Updated**: Today
