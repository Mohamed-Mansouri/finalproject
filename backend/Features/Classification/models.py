"""Classification Models - Member 1.

Predicts user's top genre preference using KNN, SVM, and XGBoost.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
from pathlib import Path
from .config import CLASSIFICATION_PARAMS, MODELS_DIR, RANDOM_STATE, TEST_SIZE

class ClassificationModels:
    """Classification models for predicting top genre."""

    def __init__(self):
        self.models = {}
        self.best_models = {}
        self.results = {}

    def train_knn(self, X_train, y_train, X_test, y_test):
        """Train KNN classifier with grid search."""
        print("\n[KNN] Training KNeighborsClassifier...")

        param_grid = {
            'n_neighbors': [5, 10, 15, 20, 25],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan']
        }

        knn = KNeighborsClassifier(n_jobs=-1)
        grid = GridSearchCV(knn, param_grid, cv=5, n_jobs=-1, verbose=1)
        grid.fit(X_train, y_train)

        self.best_models['knn'] = grid.best_estimator_
        y_pred = grid.predict(X_test)

        self.results['knn'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'best_params': grid.best_params_
        }

        print(f"  Accuracy: {self.results['knn']['accuracy']:.4f}")
        print(f"  F1 Score: {self.results['knn']['f1']:.4f}")
        return self.results['knn']

    def train_svm(self, X_train, y_train, X_test, y_test):
        """Train SVM classifier with grid search."""
        print("\n[SVM] Training SVC...")

        param_grid = {
            'C': [0.1, 1, 10, 100],
            'kernel': ['linear', 'rbf', 'poly'],
            'degree': [2, 3]
        }

        svm = SVC(random_state=RANDOM_STATE)
        grid = GridSearchCV(svm, param_grid, cv=3, n_jobs=-1, verbose=1)
        grid.fit(X_train, y_train)

        self.best_models['svm'] = grid.best_estimator_
        y_pred = grid.predict(X_test)

        self.results['svm'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'best_params': grid.best_params_
        }

        print(f"  Accuracy: {self.results['svm']['accuracy']:.4f}")
        print(f"  F1 Score: {self.results['svm']['f1']:.4f}")
        return self.results['svm']

    def train_xgboost(self, X_train, y_train, X_test, y_test):
        """Train XGBoost classifier with grid search."""
        print("\n[XGBoost] Training XGBClassifier...")

        param_grid = {
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.05, 0.1],
            'n_estimators': [100, 200],
        }

        # Get all unique classes from both train and test
        all_classes = np.unique(np.concatenate([y_train, y_test]))

        xgb = XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric='mlogloss',
            verbosity=0
        )
        grid = GridSearchCV(xgb, param_grid, cv=2, n_jobs=-1, verbose=1)
        grid.fit(X_train, y_train)

        self.best_models['xgboost'] = grid.best_estimator_
        y_pred = grid.predict(X_test)

        self.results['xgboost'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'best_params': grid.best_params_
        }

        print(f"  Accuracy: {self.results['xgboost']['accuracy']:.4f}")
        print(f"  F1 Score: {self.results['xgboost']['f1']:.4f}")
        return self.results['xgboost']

    def train_all(self, X_train, y_train, X_test, y_test):
        """Train all classification models."""
        print("\n" + "="*60)
        print("CLASSIFICATION: Training all models...")
        print("="*60)

        self.train_knn(X_train, y_train, X_test, y_test)
        self.train_svm(X_train, y_train, X_test, y_test)
        self.train_xgboost(X_train, y_train, X_test, y_test)

        self.print_summary()
        return self.results

    def print_summary(self):
        """Print summary of all model results."""
        print("\n" + "-"*60)
        print("CLASSIFICATION RESULTS SUMMARY")
        print("-"*60)

        for model_name, metrics in self.results.items():
            print(f"\n{model_name.upper()}:")
            print(f"  Accuracy:  {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall:    {metrics['recall']:.4f}")
            print(f"  F1 Score:  {metrics['f1']:.4f}")

    def save_best_model(self, model_name):
        """Save best model to disk."""
        if model_name in self.best_models:
            path = MODELS_DIR / f"{model_name}_best.pkl"
            joblib.dump(self.best_models[model_name], path)
            print(f"✓ Saved {model_name} to {path}")

    def save_all_models(self):
        """Save all best models."""
        for model_name in self.best_models:
            self.save_best_model(model_name)

    def load_model(self, model_name):
        """Load a saved model."""
        path = MODELS_DIR / f"{model_name}_best.pkl"
        if path.exists():
            return joblib.load(path)
        raise FileNotFoundError(f"Model not found: {path}")

    def predict(self, model_name, X):
        """Make predictions with a specific model."""
        model = self.load_model(model_name)
        return model.predict(X)
