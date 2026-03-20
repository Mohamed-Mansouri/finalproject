# 🎯 Team ML Project - Complete Setup Guide

Welcome to the MovieLens 25M Recommendation System project! This guide will help your team get started with development.

## 📋 Overview

This is a **4-member team project** where each member works on a specific machine learning task independently. The project uses a **modular architecture** that allows parallel development.

### Project Goals:
1. **Classification** (Member 1): Predict user's top genre preference
2. **Regression** (Member 2): Predict movie ratings
3. **Clustering** (Member 3): Segment users by genre preferences
4. **Recommendation** (Member 4): Build a hybrid recommendation system

## 🏗️ Project Structure

```
ml-25m/
├── Features/                    # ⭐ Main folder for team work
│   ├── Classification/          # Member 1's task
│   ├── Regression/              # Member 2's task
│   ├── Clustering/              # Member 3's task
│   └── Recommendation/          # Member 4's task
├── core/                        # Shared utilities (baseline)
│   ├── config.py               # Global configuration
│   ├── data_loader.py          # Data loading utilities
│   └── utils.py                # Helper functions
├── data/                        # Data directory (shared)
│   └── raw/                    # CSV files (ratings, movies, etc.)
├── models/                      # Trained models storage
│   ├── clf/                    # Classification models
│   ├── reg/                    # Regression models
│   ├── clust/                  # Clustering models
│   └── reco/                   # Recommendation models
├── app/                         # Web app (future development)
└── README.md                    # Main project README
```

## 👥 Team Member Assignment

| Role | Task | Folder | Responsibility |
|------|------|--------|-----------------|
| **Member 1** | Classification | `Features/Classification/` | Genre prediction, KNN/SVM/XGBoost |
| **Member 2** | Regression | `Features/Regression/` | Rating prediction, Ridge/Poly/RF |
| **Member 3** | Clustering | `Features/Clustering/` | User segmentation, K-Means/DBSCAN |
| **Member 4** | Recommendation | `Features/Recommendation/` | Hybrid recommender, Collaborative + Content |

## 🚀 Getting Started

### Step 1: Setup Environment

```bash
# Clone the repository
git clone <repo-url>
cd ml-25m

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Prepare Data

1. Download the MovieLens 25M dataset
2. Extract CSV files to: `data/raw/`
3. Required files:
   - `ratings.csv`
   - `movies.csv`
   - `tags.csv` (optional)

### Step 3: Choose Your Task

As a team member, you'll work **only** in your assigned folder:

**For Member 1 (Classification):**
```bash
cd Features/Classification
python train.py
```

**For Member 2 (Regression):**
```bash
cd Features/Regression
python train.py
```

**For Member 3 (Clustering):**
```bash
cd Features/Clustering
python train.py
```

**For Member 4 (Recommendation):**
```bash
cd Features/Recommendation
python train.py
```

## 📖 Task Overview

### Task 1: Classification - Member 1

**Goal:** Predict a user's top genre preference

**Models:**
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- XGBoost

**Key Files:**
- `Features/Classification/config.py` - Hyperparameters
- `Features/Classification/models.py` - Model implementations
- `Features/Classification/train.py` - Training pipeline

**What to do:**
1. Review the implementation
2. Experiment with hyperparameters
3. Try different feature engineering
4. Improve model accuracy

---

### Task 2: Regression - Member 2

**Goal:** Predict movie ratings

**Models:**
- Ridge Regression
- Polynomial Regression
- Random Forest Regressor

**Key Files:**
- `Features/Regression/config.py` - Hyperparameters
- `Features/Regression/models.py` - Model implementations
- `Features/Regression/train.py` - Training pipeline

**What to do:**
1. Review the implementation
2. Add more features
3. Tune hyperparameters
4. Improve RMSE/R² metrics

---

### Task 3: Clustering - Member 3

**Goal:** Segment users by genre preferences

**Models:**
- K-Means Clustering
- DBSCAN

**Key Files:**
- `Features/Clustering/config.py` - Hyperparameters
- `Features/Clustering/models.py` - Model implementations
- `Features/Clustering/train.py` - Training pipeline

**What to do:**
1. Review clustering approach
2. Optimize number of clusters
3. Improve silhouette/Davies-Bouldin scores
4. Analyze user segments

---

### Task 4: Recommendation - Member 4

**Goal:** Build a hybrid recommendation system

**Approaches:**
- Collaborative Filtering (KNN on user-item matrix)
- Content-Based Filtering (Genre similarity)
- Hybrid (Weighted combination)

**Key Files:**
- `Features/Recommendation/config.py` - Hyperparameters
- `Features/Recommendation/models.py` - Model implementations
- `Features/Recommendation/train.py` - Training pipeline

**What to do:**
1. Understand collaborative vs content-based
2. Improve SVD components
3. Tune hybrid weights
4. Evaluate recommendation quality

## 🔄 Git Workflow

### Creating Your Branch

```bash
# Update main first
git checkout main
git pull origin main

# Create your feature branch
git checkout -b member1/feature-name
```

### Committing Your Work

```bash
# Stage your changes (only your folder)
git add Features/YourTask/

# Commit with descriptive message
git commit -m "Feature: Description of changes"

# Push to GitHub
git push origin member1/feature-name
```

### Creating a Pull Request

1. Go to GitHub repository
2. Click "New Pull Request"
3. Select your branch
4. Add description:
   - What you changed
   - Why you changed it
   - Results/improvements
5. Request review from teammates

### Merging Your PR

Once approved:
```bash
git checkout main
git pull origin main
git merge member1/feature-name
```

## 📊 Shared Resources

All tasks share these resources:

**Core Module** (`core/`):
- `config.py` - Global settings, constants, hyperparameters
- `data_loader.py` - Load MovieLens data
- `utils.py` - Utility functions

**Data** (`data/raw/`):
- `ratings.csv` - User ratings
- `movies.csv` - Movie metadata
- `tags.csv` - User tags

**Models** (`models/`):
- Each task has its own subdirectory
- Saves trained models as `.pkl` files

## 💾 File Modifications

### ✅ What You CAN Modify:
- Your own task folder (`Features/YourTask/`)
- Your `config.py` hyperparameters
- Your `models.py` implementations
- Your `train.py` pipeline

### ❌ What You CANNOT Modify (without discussion):
- Other members' folders
- `core/` directory (discuss first)
- Main `README.md`
- Global configuration

## 🧪 Testing Your Code

Before committing:

```bash
# Navigate to your folder
cd Features/YourTask/

# Run your training
python train.py

# Check for errors
# Verify models are saved in models/

# Review output metrics
```

## 📝 Commit Message Format

```
Feature: Short description (max 50 chars)

- Detailed change 1
- Detailed change 2
- Improvement/bug fix
- Results/metrics

Resolves #123  (if applicable)
```

Example:
```
Feature: Improve classification accuracy with feature engineering

- Added interaction features for genre preferences
- Implemented polynomial feature expansion
- Grid search for optimal hyperparameters
- Improved accuracy from 0.75 to 0.82

Resolves #45
```

## 🐛 Common Issues

**Issue: Import Error**
```
ModuleNotFoundError: No module named 'core'
```
**Solution:** Make sure you're running from the project root: `python -m Features.YourTask.train`

**Issue: Data Not Found**
```
FileNotFoundError: Data file not found
```
**Solution:** Download MovieLens 25M and extract CSV files to `data/raw/`

**Issue: Memory Issues**
```
MemoryError during training
```
**Solution:** Reduce `SAMPLE_RATINGS` in your `config.py`

## 📚 Additional Resources

- **Project README:** See `README.md`
- **Features Guide:** See `Features/README.md`
- **GitHub Workflow:** See `GITHUB_WORKFLOW.md`
- **Setup Instructions:** See `SETUP_SUMMARY.txt`

## 🎓 Learning Objectives

Each member will learn:
- **Member 1 (Classification):** Multi-class classification, hyperparameter tuning
- **Member 2 (Regression):** Regression techniques, feature engineering
- **Member 3 (Clustering):** Unsupervised learning, cluster evaluation
- **Member 4 (Recommendation):** Hybrid systems, collaborative + content filtering

## 🤝 Team Communication

- **Discuss architecture changes** before implementing
- **Update teammates** about blockers/issues
- **Review each other's PRs** for quality
- **Share insights** about hyperparameter effects

## ✅ Checklist for Each Member

- [ ] Environment setup complete
- [ ] Cloned repository
- [ ] Downloaded and extracted data
- [ ] Created feature branch
- [ ] Reviewed task README
- [ ] Ran initial training
- [ ] Understood model implementations
- [ ] Made first improvement
- [ ] Created Pull Request
- [ ] Got PR review approval
- [ ] Merged to main

## 🎉 Success Criteria

Your task is successful when:
1. ✅ Code runs without errors
2. ✅ Models train and save successfully
3. ✅ Metrics show improvement over baseline
4. ✅ Code is well-documented
5. ✅ Changes are in Git with clear history
6. ✅ Team members reviewed your PR

---

**Ready to start? Go to `Features/README.md` for your specific task!** 🚀
