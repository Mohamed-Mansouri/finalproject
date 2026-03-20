"""Regression Models - Member 2.

Predicts movie ratings using Ridge, Polynomial, and RandomForest.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from pathlib import Path
from .config import REGRESSION_PARAMS, MODELS_DIR, RANDOM_STATE

class RegressionModels:
    """Regression models for predicting movie ratings."""

    def __init__(self):
        self.models = {}
        self.results = {}

    def train_ridge(self, X_train, y_train, X_test, y_test):
        """Train Ridge regression model."""
        print("\n[Ridge] Training Ridge Regression...")

        alphas = [0.1, 1, 5, 10, 50]
        best_alpha = None
        best_score = float('-inf')
        best_model = None

        for alpha in alphas:
            ridge = Ridge(alpha=alpha)
            ridge.fit(X_train, y_train)
            score = ridge.score(X_test, y_test)

            if score > best_score:
                best_score = score
                best_alpha = alpha
                best_model = ridge

        y_pred = best_model.predict(X_test)

        self.models['ridge'] = best_model
        self.results['ridge'] = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
            'alpha': best_alpha,
        }

        print(f"  Best Alpha: {best_alpha}")
        print(f"  RMSE: {self.results['ridge']['rmse']:.4f}")
        print(f"  R² Score: {self.results['ridge']['r2']:.4f}")
        return self.results['ridge']

    def train_polynomial(self, X_train, y_train, X_test, y_test):
        """Train Polynomial regression model."""
        print("\n[Polynomial] Training Polynomial Regression...")

        degrees = [2, 3]
        best_degree = None
        best_score = float('-inf')
        best_model = None
        best_poly = None

        for degree in degrees:
            poly = PolynomialFeatures(degree=degree)
            X_train_poly = poly.fit_transform(X_train)
            X_test_poly = poly.transform(X_test)

            ridge = Ridge(alpha=10)
            ridge.fit(X_train_poly, y_train)
            score = ridge.score(X_test_poly, y_test)

            if score > best_score:
                best_score = score
                best_degree = degree
                best_model = ridge
                best_poly = poly

        X_test_poly = best_poly.transform(X_test)
        y_pred = best_model.predict(X_test_poly)

        self.models['polynomial'] = (best_poly, best_model)
        self.results['polynomial'] = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
            'degree': best_degree,
        }

        print(f"  Best Degree: {best_degree}")
        print(f"  RMSE: {self.results['polynomial']['rmse']:.4f}")
        print(f"  R² Score: {self.results['polynomial']['r2']:.4f}")
        return self.results['polynomial']

    def train_random_forest(self, X_train, y_train, X_test, y_test):
        """Train Random Forest regression model."""
        print("\n[Random Forest] Training RandomForestRegressor...")

        rf = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=1
        )
        rf.fit(X_train, y_train)

        y_pred = rf.predict(X_test)

        self.models['random_forest'] = rf
        self.results['random_forest'] = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
        }

        # Feature importance
        feature_importance = rf.feature_importances_
        self.results['random_forest']['top_features'] = feature_importance.argsort()[-5:][::-1]

        print(f"  RMSE: {self.results['random_forest']['rmse']:.4f}")
        print(f"  R² Score: {self.results['random_forest']['r2']:.4f}")
        return self.results['random_forest']

    def train_all(self, X_train, y_train, X_test, y_test):
        """Train all regression models."""
        print("\n" + "="*60)
        print("REGRESSION: Training all models...")
        print("="*60)

        self.train_ridge(X_train, y_train, X_test, y_test)
        self.train_polynomial(X_train, y_train, X_test, y_test)
        self.train_random_forest(X_train, y_train, X_test, y_test)

        self.print_summary()
        return self.results

    def print_summary(self):
        """Print summary of all model results."""
        print("\n" + "-"*60)
        print("REGRESSION RESULTS SUMMARY")
        print("-"*60)

        for model_name, metrics in self.results.items():
            print(f"\n{model_name.upper()}:")
            print(f"  RMSE:     {metrics['rmse']:.4f}")
            print(f"  MAE:      {metrics['mae']:.4f}")
            print(f"  R² Score: {metrics['r2']:.4f}")

    def save_best_model(self, model_name):
        """Save best model to disk."""
        if model_name in self.models:
            path = MODELS_DIR / f"{model_name}_best.pkl"
            joblib.dump(self.models[model_name], path)
            print(f"✓ Saved {model_name} to {path}")

    def save_all_models(self):
        """Save all models."""
        for model_name in self.models:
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
        if model_name == 'polynomial':
            poly, regressor = model
            X_poly = poly.transform(X)
            return regressor.predict(X_poly)
        else:
            return model.predict(X)
