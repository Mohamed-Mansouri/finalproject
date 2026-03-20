# 👥 Team Member Assignments & Quick Start

## Assignment Packages

Print this file and give each member their section. Each member should:
1. Read their assignment
2. Navigate to their folder
3. Follow the quick start steps
4. Start development

---

# 🎯 MEMBER 1 - CLASSIFICATION

**Your Task:** Predict user's top genre preference

**Your Folder:** `Features/Classification/`

## Quick Start (5 minutes)

```bash
# 1. Navigate to your folder
cd Features/Classification

# 2. Understand your structure
ls -la
# You should see: __init__.py, config.py, models.py, train.py

# 3. Run your training
python train.py

# 4. Check results
ls -la models/
# Should see: knn_best.pkl, svm_best.pkl, xgboost_best.pkl
```

## Your Files

| File | Purpose | What You'll Edit |
|------|---------|-----------------|
| `config.py` | Hyperparameters | Tune KNN neighbors, SVM kernel, XGBoost depth |
| `models.py` | Model implementations | Add new algorithms, improve grid search |
| `train.py` | Training pipeline | Feature engineering, data preparation |

## Your Models

- **KNN:** K-Nearest Neighbors classifier
- **SVM:** Support Vector Machine with grid search
- **XGBoost:** Gradient boosting classifier

## Success Metrics

```
Target: Maximize accuracy and F1 score
- Baseline accuracy: ~0.75
- Goal: > 0.82
```

## Key Experiments to Try

1. Adjust number of neighbors in KNN (5, 10, 15, 20, 25)
2. Try different kernels in SVM (linear, rbf, poly)
3. Tune XGBoost depth (3, 5, 7, 10)
4. Add more features in `train.py` prepare_data()
5. Try different feature scaling methods

## Git Workflow

```bash
# Create your branch
git checkout -b member1/classification-improvements

# After changes
git add Features/Classification/
git commit -m "Feature: Improve classification accuracy"
git push origin member1/classification-improvements

# Create PR on GitHub
```

## Need Help?

- See `Features/README.md` for detailed guide
- See `TEAM_GUIDE.md` for team workflow
- Check `core/data_loader.py` for data access

---

# 🎯 MEMBER 2 - REGRESSION

**Your Task:** Predict movie ratings

**Your Folder:** `Features/Regression/`

## Quick Start (5 minutes)

```bash
# 1. Navigate to your folder
cd Features/Regression

# 2. Understand your structure
ls -la
# You should see: __init__.py, config.py, models.py, train.py

# 3. Run your training
python train.py

# 4. Check results
ls -la models/
# Should see: ridge_best.pkl, polynomial_best.pkl, random_forest_best.pkl
```

## Your Files

| File | Purpose | What You'll Edit |
|------|---------|-----------------|
| `config.py` | Hyperparameters | Ridge alpha, polynomial degree, RF parameters |
| `models.py` | Model implementations | Add algorithms, improve feature scaling |
| `train.py` | Training pipeline | Feature engineering, target engineering |

## Your Models

- **Ridge:** Ridge regression with alpha tuning
- **Polynomial:** Polynomial features + Ridge
- **Random Forest:** Random forest regressor

## Success Metrics

```
Target: Minimize RMSE and maximize R²
- Baseline RMSE: ~1.2
- Goal: < 0.95
- Baseline R²: ~0.55
- Goal: > 0.70
```

## Key Experiments to Try

1. Adjust Ridge alpha (0.1, 1, 5, 10, 50, 100)
2. Try polynomial degrees (2, 3, 4)
3. Tune RandomForest parameters (n_estimators, max_depth)
4. Add temporal features in `train.py`
5. Add user and movie biases
6. Normalize target variable

## Git Workflow

```bash
# Create your branch
git checkout -b member2/regression-improvements

# After changes
git add Features/Regression/
git commit -m "Feature: Improve regression RMSE"
git push origin member2/regression-improvements

# Create PR on GitHub
```

## Need Help?

- See `Features/README.md` for detailed guide
- See `TEAM_GUIDE.md` for team workflow
- Check `core/data_loader.py` for data access

---

# 🎯 MEMBER 3 - CLUSTERING

**Your Task:** Segment users by genre preferences

**Your Folder:** `Features/Clustering/`

## Quick Start (5 minutes)

```bash
# 1. Navigate to your folder
cd Features/Clustering

# 2. Understand your structure
ls -la
# You should see: __init__.py, config.py, models.py, train.py

# 3. Run your training
python train.py

# 4. Check results
ls -la models/
# Should see: kmeans_best.pkl, dbscan_best.pkl, pca.pkl
```

## Your Files

| File | Purpose | What You'll Edit |
|------|---------|-----------------|
| `config.py` | Hyperparameters | Number of clusters, DBSCAN eps/min_samples |
| `models.py` | Model implementations | Add clustering algorithms, metrics |
| `train.py` | Training pipeline | Feature engineering, dimensionality reduction |

## Your Models

- **K-Means:** K-means clustering with optimal k
- **DBSCAN:** Density-based clustering
- **PCA:** For visualization

## Success Metrics

```
Target: Maximize silhouette score
- Baseline silhouette: ~0.35
- Goal: > 0.50
- Good Davies-Bouldin: < 1.0
- Good Calinski-Harabasz: > 500
```

## Key Experiments to Try

1. Try different cluster counts (3, 4, 5, 6, 7, 8)
2. Tune DBSCAN eps (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
3. Adjust DBSCAN min_samples (3, 5, 10)
4. Add more features in `train.py` prepare_data()
5. Try different distance metrics
6. Implement hierarchical clustering

## Git Workflow

```bash
# Create your branch
git checkout -b member3/clustering-improvements

# After changes
git add Features/Clustering/
git commit -m "Feature: Improve clustering silhouette score"
git push origin member3/clustering-improvements

# Create PR on GitHub
```

## Need Help?

- See `Features/README.md` for detailed guide
- See `TEAM_GUIDE.md` for team workflow
- Check `core/data_loader.py` for data access

---

# 🎯 MEMBER 4 - RECOMMENDATION

**Your Task:** Build a hybrid recommendation system

**Your Folder:** `Features/Recommendation/`

## Quick Start (5 minutes)

```bash
# 1. Navigate to your folder
cd Features/Recommendation

# 2. Understand your structure
ls -la
# You should see: __init__.py, config.py, models.py, train.py

# 3. Run your training
python train.py

# 4. Check results
ls -la models/
# Should see: collaborative_best.pkl, content_best.pkl, hybrid_best.pkl
```

## Your Files

| File | Purpose | What You'll Edit |
|------|---------|-----------------|
| `config.py` | Hyperparameters | KNN neighbors, hybrid ratios |
| `models.py` | Model implementations | Algorithms, weighting schemes |
| `train.py` | Training pipeline | Feature engineering, matrix creation |

## Your Models

- **Collaborative:** User-user similarity via SVD + KNN
- **Content-Based:** Item-item similarity via genre features
- **Hybrid:** Weighted combination of both

## Success Metrics

```
Target: Generate diverse, relevant recommendations
- Baseline recall@10: ~0.20
- Goal: > 0.35
- Baseline coverage: ~0.40
- Goal: > 0.60
```

## Key Experiments to Try

1. Adjust SVD components (20, 30, 50, 100)
2. Tune KNN neighbors (3, 5, 6, 10)
3. Change hybrid weights (0.4/0.6, 0.45/0.55, 0.5/0.5)
4. Add more content features
5. Implement matrix factorization
6. Try different similarity metrics

## Git Workflow

```bash
# Create your branch
git checkout -b member4/recommendation-improvements

# After changes
git add Features/Recommendation/
git commit -m "Feature: Improve hybrid recommendation system"
git push origin member4/recommendation-improvements

# Create PR on GitHub
```

## Need Help?

- See `Features/README.md` for detailed guide
- See `TEAM_GUIDE.md` for team workflow
- Check `core/data_loader.py` for data access

---

## 🎓 Next Steps

1. **Each member** goes to their folder
2. **Run the training script** to confirm setup works
3. **Review the code** to understand the implementation
4. **Identify improvements** for your model
5. **Create a feature branch** and start developing
6. **Commit and push** your improvements
7. **Create a Pull Request** for team review

## 📞 Communication

- **Stuck?** Ask teammates in Issues
- **Want to change architecture?** Discuss in Pull Request
- **Need help?** See `TEAM_GUIDE.md`

---

**Good luck! 🚀**

Remember: Each member is responsible for their own folder. Work independently but communicate with your team!
