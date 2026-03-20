"""Recommendation Models - Member 4.

Hybrid recommendation system combining collaborative and content-based filtering.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
import joblib
from pathlib import Path
from .config import RECOMMENDATION_PARAMS, MODELS_DIR, RANDOM_STATE

class RecommendationModels:
    """Hybrid recommendation system."""

    def __init__(self):
        self.models = {}
        self.results = {}
        self.user_item_matrix = None
        self.content_features = None

    def train_collaborative_filtering(self, user_item_matrix):
        """Train collaborative filtering using user-item matrix."""
        print("\n[Collaborative Filtering] Training KNN on user-item matrix...")

        # Reduce dimensionality with SVD
        svd = TruncatedSVD(n_components=50, random_state=RANDOM_STATE)
        user_vectors = svd.fit_transform(user_item_matrix)

        print(f"  User vectors shape: {user_vectors.shape}")
        print(f"  Explained variance: {svd.explained_variance_ratio_.sum():.4f}")

        # Train KNN on reduced vectors
        knn = NearestNeighbors(
            n_neighbors=6,
            metric='cosine',
            algorithm='brute',
            n_jobs=-1
        )
        knn.fit(user_vectors)

        self.models['collaborative'] = {
            'svd': svd,
            'user_vectors': user_vectors,
            'knn': knn,
            'user_item_matrix': user_item_matrix,
        }

        self.results['collaborative'] = {
            'n_components': 50,
            'explained_variance': svd.explained_variance_ratio_.sum(),
            'n_users': user_item_matrix.shape[0],
            'n_items': user_item_matrix.shape[1],
        }

        print(f"  ✓ Trained on {user_item_matrix.shape[0]} users, {user_item_matrix.shape[1]} items")
        return self.results['collaborative']

    def train_content_based(self, content_features):
        """Train content-based filtering."""
        print("\n[Content-Based] Training content similarity...")

        # Compute content similarity matrix
        content_similarity = cosine_similarity(content_features)

        # Store content features and similarity
        self.content_features = content_features
        self.models['content'] = {
            'features': content_features,
            'similarity': content_similarity,
        }

        self.results['content'] = {
            'n_items': content_features.shape[0],
            'n_features': content_features.shape[1],
            'avg_similarity': content_similarity.mean(),
        }

        print(f"  ✓ Computed similarity for {content_features.shape[0]} items")
        print(f"  Average similarity: {content_similarity.mean():.4f}")
        return self.results['content']

    def train_hybrid(self, user_item_matrix, content_features):
        """Train hybrid recommendation system."""
        print("\n[Hybrid] Combining collaborative and content-based...")

        # Train both approaches
        self.train_collaborative_filtering(user_item_matrix)
        self.train_content_based(content_features)

        self.models['hybrid'] = {
            'collaborative': self.models['collaborative'],
            'content': self.models['content'],
            'collaborative_ratio': RECOMMENDATION_PARAMS['hybrid']['collaborative_ratio'],
            'content_ratio': RECOMMENDATION_PARAMS['hybrid']['content_ratio'],
        }

        self.results['hybrid'] = {
            'collaborative_ratio': RECOMMENDATION_PARAMS['hybrid']['collaborative_ratio'],
            'content_ratio': RECOMMENDATION_PARAMS['hybrid']['content_ratio'],
            'collaborative_metrics': self.results['collaborative'],
            'content_metrics': self.results['content'],
        }

        return self.results['hybrid']

    def recommend_collaborative(self, user_idx, n_recommendations=10):
        """Get recommendations using collaborative filtering."""
        if 'collaborative' not in self.models:
            raise ValueError("Collaborative model not trained")

        knn = self.models['collaborative']['knn']
        user_vectors = self.models['collaborative']['user_vectors']
        user_item_matrix = self.models['collaborative']['user_item_matrix']

        # Find similar users
        distances, indices = knn.kneighbors(user_vectors[user_idx:user_idx+1], n_neighbors=6)

        # Get items liked by similar users
        similar_users = indices[0][1:]  # Exclude self
        recommendations = {}

        for similar_user in similar_users:
            rated_items = np.where(user_item_matrix[similar_user] > 0)[0]
            for item_idx in rated_items:
                if user_item_matrix[user_idx, item_idx] == 0:  # User hasn't rated
                    if item_idx not in recommendations:
                        recommendations[item_idx] = 0
                    recommendations[item_idx] += user_item_matrix[similar_user, item_idx]

        # Sort and return top recommendations
        top_items = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]
        return [item[0] for item in top_items]

    def recommend_content(self, item_idx, n_recommendations=10):
        """Get recommendations using content-based filtering."""
        if 'content' not in self.models:
            raise ValueError("Content model not trained")

        similarity = self.models['content']['similarity']

        # Get items similar to given item
        item_similarities = similarity[item_idx]
        top_similar = np.argsort(item_similarities)[-n_recommendations-1:-1][::-1]

        return top_similar

    def recommend_hybrid(self, user_idx, item_idx, n_recommendations=10):
        """Get recommendations using hybrid approach."""
        if 'hybrid' not in self.models:
            raise ValueError("Hybrid model not trained")

        # Get both recommendations
        collab_recs = self.recommend_collaborative(user_idx, n_recommendations * 2)
        content_recs = self.recommend_content(item_idx, n_recommendations * 2)

        # Combine based on ratios
        collab_ratio = RECOMMENDATION_PARAMS['hybrid']['collaborative_ratio']
        content_ratio = RECOMMENDATION_PARAMS['hybrid']['content_ratio']

        recommendations = {}
        for i, item in enumerate(collab_recs):
            recommendations[item] = (1 - (i / len(collab_recs))) * collab_ratio

        for i, item in enumerate(content_recs):
            if item not in recommendations:
                recommendations[item] = 0
            recommendations[item] += (1 - (i / len(content_recs))) * content_ratio

        # Sort and return top
        top_items = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]
        return [item[0] for item in top_items]

    def train_all(self, user_item_matrix, content_features):
        """Train all recommendation models."""
        print("\n" + "="*60)
        print("RECOMMENDATION: Training all models...")
        print("="*60)

        self.train_hybrid(user_item_matrix, content_features)
        self.print_summary()
        return self.results

    def print_summary(self):
        """Print summary of results."""
        print("\n" + "-"*60)
        print("RECOMMENDATION RESULTS SUMMARY")
        print("-"*60)

        for model_name, metrics in self.results.items():
            print(f"\n{model_name.upper()}:")
            for key, value in metrics.items():
                if isinstance(value, dict):
                    continue
                elif isinstance(value, float):
                    print(f"  {key}: {value:.4f}")
                else:
                    print(f"  {key}: {value}")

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
