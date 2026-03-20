# Features - Team Implementation Guide

This folder contains 4 independent feature modules, each managed by one team member. Each module is self-contained and can be developed independently.

## 📋 Project Structure

```
Features/
├── Classification/       # Member 1 - Predict top genre
│   ├── __init__.py
│   ├── config.py         # Task-specific hyperparameters
│   ├── models.py         # Model implementations
│   └── train.py          # Training pipeline
├── Regression/           # Member 2 - Predict movie ratings
│   ├── __init__.py
│   ├── config.py
│   ├── models.py
│   └── train.py
├── Clustering/           # Member 3 - User segmentation
│   ├── __init__.py
│   ├── config.py
│   ├── models.py
│   └── train.py
└── Recommendation/       # Member 4 - Hybrid recommendations
    ├── __init__.py
    ├── config.py
    ├── models.py
    └── train.py
```

## 👥 Team Assignments

| Member | Task | Folder | Goal |
|--------|------|--------|------|
| **Member 1** | Classification | `Features/Classification/` | Predict user's top genre preference |
| **Member 2** | Regression | `Features/Regression/` | Predict movie ratings |
| **Member 3** | Clustering | `Features/Clustering/` | Segment users by genre preferences |
| **Member 4** | Recommendation | `Features/Recommendation/` | Hybrid recommendation system |

## 🚀 Quick Start

### For Each Member:

1. **Navigate to your task folder:**
   ```bash
   cd Features/Classification  # or Regression, Clustering, Recommendation
   ```

2. **Review your module structure:**
   - `config.py` - Hyperparameters and settings for your task
   - `models.py` - Model implementations and training logic
   - `train.py` - Main training pipeline

3. **Run your training:**
   ```bash
   python -m Features.Classification.train
   # or
   python Features/Classification/train.py
   ```

## 📝 File Descriptions

### `config.py`
Contains task-specific configuration:
- Model hyperparameters (tuned for your task)
- Directory paths (models, logs)
- Data settings (sample size, features)
- ML settings (random state, test size)

### `models.py`
Contains all model implementations:
- Model class with multiple algorithms
- Training methods for each algorithm
- Evaluation metrics
- Save/load functionality

### `train.py`
Main entry point:
- Data loading (uses shared `core.data_loader`)
- Feature preparation
- Model training
- Results saving

## 🔄 Workflow

### Development Workflow:

1. **Create a feature branch:**
   ```bash
   git checkout -b member1/classification-improvements
   ```

2. **Make your changes in your folder:**
   - Update `config.py` for different hyperparameters
   - Improve `models.py` with better algorithms
   - Enhance `train.py` for better feature engineering

3. **Test locally:**
   ```bash
   python Features/YourTask/train.py
   ```

4. **Commit your changes:**
   ```bash
   git add Features/YourTask/
   git commit -m "Improve YourTask: description of changes"
   ```

5. **Push to GitHub:**
   ```bash
   git push origin member1/classification-improvements
   ```

6. **Create Pull Request on GitHub**
   - Link to any related issues
   - Describe your improvements

## 📊 Shared Resources

All tasks use these shared modules (in `../core/`):
- `data_loader.py` - Load dataset files
- `config.py` - Global settings and constants
- `utils.py` - Utility functions
- Data files - `../data/raw/`
- Models directory - `../models/`

## 🎯 Implementation Checklist for Each Member

- [ ] Understand your task goal
- [ ] Review the provided model implementations
- [ ] Test training locally
- [ ] Experiment with hyperparameters in `config.py`
- [ ] Try different algorithms in `models.py`
- [ ] Evaluate performance metrics
- [ ] Commit improvements
- [ ] Create PR with results summary

## 📦 Model Storage

Trained models are saved to:
```
../models/
├── clf/          # Classification models
├── reg/          # Regression models
├── clust/        # Clustering models
└── reco/         # Recommendation models
```

Each task's `models.py` has `save_all_models()` and `load_model()` methods.

## 🤝 Collaboration Notes

- **Keep your folder independent** - Don't modify other members' files
- **Use shared utilities** - Leverage `core.data_loader` and `core.utils`
- **Document changes** - Update comments in your code
- **Test thoroughly** - Run your training script before committing
- **Communicate** - Discuss architectural decisions in issues/PRs

## 🐛 Debugging

Each task has a `logs/` directory where training logs are saved.

Common issues:
- **Import errors** - Ensure you're running from project root
- **Data not found** - Check that `data/raw/` has CSV files
- **Memory issues** - Reduce `SAMPLE_RATINGS` in your `config.py`

## 📚 Additional Resources

- See `../README.md` for full project overview
- See `../SETUP_SUMMARY.txt` for environment setup
- See `../GITHUB_WORKFLOW.md` for Git workflow details
