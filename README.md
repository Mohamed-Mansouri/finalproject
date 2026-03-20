# MovieLens 25M Recommendation System - Team Project

## 🎯 Project Overview

A **4-member team project** building a complete machine learning recommendation system using the MovieLens 25M dataset. Each team member works independently on their assigned task.

## 👥 Team Structure

| Member | Task | Folder | Goal |
|--------|------|--------|------|
| **Member 1** | Classification | `Features/Classification/` | Predict user's top genre |
| **Member 2** | Regression | `Features/Regression/` | Predict movie ratings |
| **Member 3** | Clustering | `Features/Clustering/` | Segment users by preferences |
| **Member 4** | Recommendation | `Features/Recommendation/` | Build hybrid recommender |

## 📁 Project Structure

```
finalproject/
├── Features/                          [Main team work area]
│   ├── Classification/               [Member 1]
│   ├── Regression/                   [Member 2]
│   ├── Clustering/                   [Member 3]
│   └── Recommendation/               [Member 4]
├── core/                             [Shared utilities]
├── data/raw/                         [Download dataset here]
├── models/                           [Trained models saved here]
├── TEAM_GUIDE.md                     [⭐ START HERE]
├── MEMBER_ASSIGNMENTS.md             [Individual instructions]
├── PROJECT_STRUCTURE.txt             [Complete file structure]
└── requirements.txt                  [Dependencies]
```

## 🚀 Quick Start

### 1. Setup Environment
```bash
cd finalproject
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download Data
- Get MovieLens 25M from: https://grouplens.org/datasets/movielens/25m/
- Extract CSV files to: `data/raw/`

### 3. Choose Your Role
```bash
# Member 1 - Classification
cd Features/Classification && python train.py

# Member 2 - Regression
cd Features/Regression && python train.py

# Member 3 - Clustering
cd Features/Clustering && python train.py

# Member 4 - Recommendation
cd Features/Recommendation && python train.py
```

## 📖 Documentation

- **TEAM_GUIDE.md** - Complete onboarding and team workflow
- **MEMBER_ASSIGNMENTS.md** - Individual assignment with quick start
- **Features/README.md** - Details about all feature modules
- **PROJECT_STRUCTURE.txt** - Complete file and folder structure
- **GITHUB_WORKFLOW.md** - Git collaboration guidelines

## 🤝 Collaboration

1. Create your feature branch: `git checkout -b memberX/task-improvements`
2. Work only in your folder: `Features/YourTask/`
3. Commit changes: `git add Features/YourTask/ && git commit -m "Feature: description"`
4. Push and create Pull Request: `git push origin memberX/task-improvements`

## 📊 Each Task Includes

### Classification (Member 1)
- KNN, SVM, XGBoost classifiers
- Grid search with cross-validation
- Accuracy, precision, recall, F1 metrics

### Regression (Member 2)
- Ridge, Polynomial, Random Forest regressors
- Hyperparameter tuning
- RMSE, MAE, R² metrics

### Clustering (Member 3)
- K-Means, DBSCAN clustering
- Automatic cluster selection
- Silhouette, Davies-Bouldin scores

### Recommendation (Member 4)
- Collaborative filtering (SVD + KNN)
- Content-based filtering (genres)
- Hybrid recommendation system

## 📊 Success Metrics

| Task | Baseline | Goal |
|------|----------|------|
| Classification | Accuracy: 0.75 | > 0.82 |
| Regression | RMSE: 1.2 | < 0.95 |
| Clustering | Silhouette: 0.35 | > 0.50 |
| Recommendation | Recall@10: 0.20 | > 0.35 |

## 🧪 Testing

Before committing:
```bash
cd Features/YourTask/
python train.py
```

Verify:
- ✅ No errors during execution
- ✅ Models saved in `models/`
- ✅ Metrics shown in output
- ✅ Performance improved from baseline

## 📝 Commit Message Format

```
Feature: Short description (max 50 chars)

- Detailed change 1
- Detailed change 2
- Results/improvements achieved

Related: #issue-number
```

## ❓ Common Questions

**Q: Can I modify other members' folders?**
A: No, keep changes in your own `Features/YourTask/` folder

**Q: Can I change the core module?**
A: Discuss with team first, then proceed with approval

**Q: What if my data is too large?**
A: Reduce `SAMPLE_RATINGS` in your `config.py`

**Q: How do I load data?**
A: Use `core.data_loader.DataLoader()` - see your `train.py`

## 🔗 Useful Resources

- [MovieLens Documentation](https://grouplens.org/datasets/movielens/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Pandas Documentation](https://pandas.pydata.org/)

## ✅ Project Checklist

- [ ] Environment setup complete
- [ ] Data downloaded and extracted
- [ ] Repository initialized and pushed
- [ ] Team members assigned and notified
- [ ] Each member runs initial training
- [ ] First improvements committed
- [ ] Pull requests created and reviewed
- [ ] All 4 tasks completed
- [ ] Models performing above baseline
- [ ] Code merged and documented

## 🎉 Ready to Start!

1. Read **TEAM_GUIDE.md** first
2. Find your assignment in **MEMBER_ASSIGNMENTS.md**
3. Navigate to `Features/YourTask/`
4. Run `python train.py`
5. Start improving!

---

**Good luck with your project!** 🚀

For help: See TEAM_GUIDE.md or MEMBER_ASSIGNMENTS.md
