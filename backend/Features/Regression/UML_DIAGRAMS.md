# Regression Pipeline - UML Diagrams

## 1. Class Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        Data Layer                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌────────────────────┐  ┌─────────────────┐  ┌──────────────┐│
│  │  RatingData        │  │  MovieData      │  │  GenomeScore ││
│  ├────────────────────┤  ├─────────────────┤  ├──────────────┤│
│  │ - userId: int      │  │ - movieId: int  │  │ - movieId    ││
│  │ - movieId: int     │  │ - title: str    │  │ - tagId      ││
│  │ - rating: float    │  │ - genres: str   │  │ - relevance  ││
│  │ - timestamp: int   │  │ - year: int     │  └──────────────┘│
│  └────────────────────┘  └─────────────────┘                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
           │                    │                    │
           ↓                    ↓                    ↓
┌─────────────────────────────────────────────────────────────────┐
│                    DataLoader                                   │
├─────────────────────────────────────────────────────────────────┤
│ + load_ratings_sample(n=50000): DataFrame                       │
│ + load_movies(): DataFrame                                      │
│ + load_genome_scores(): DataFrame                               │
│ + merge_data(): DataFrame                                       │
└─────────────────────────────────────────────────────────────────┘
           │
           ↓
┌─────────────────────────────────────────────────────────────────┐
│                   FeatureEngineering                             │
├─────────────────────────────────────────────────────────────────┤
│ + extract_user_stats(): dict                                    │
│ + extract_movie_stats(): dict                                   │
│ + calculate_bias_features(): array                              │
│ + calculate_popularity(): array                                 │
│ + calculate_interaction(): array                                │
│ + create_genre_dummies(): array                                 │
│ + extract_temporal_features(): array                            │
│ + build_feature_matrix(n=50000): (X, y)                         │
│                                                                 │
│ Output: 37 features per rating                                 │
│  [user_stats(5) + movie_stats(5) + bias(3) + pop(2) +           │
│   activity(1) + interaction(1) + genres(20)]                   │
└─────────────────────────────────────────────────────────────────┘
           │
           ↓
┌─────────────────────────────────────────────────────────────────┐
│               RegressionTrainer                                  │
├─────────────────────────────────────────────────────────────────┤
│ - X_train: array (40K, 37)                                      │
│ - X_test: array (10K, 37)                                       │
│ - y_train: array (40K,)                                         │
│ - y_test: array (10K,)                                          │
│ - scaler: StandardScaler                                        │
│ - random_state: int = 42                                        │
│                                                                 │
│ + split_data(test_size=0.2)                                     │
│ + scale_features(X): array                                      │
│ + train_random_forest(): dict                                   │
│ + train_ridge(alpha=5): dict                                    │
│ + train_poly_ridge(degree=2, alpha=10): dict                    │
│ + evaluate_model(y_pred, y_test): RMSE                          │
│ + save_models(path): None                                       │
└─────────────────────────────────────────────────────────────────┘
           │
           ↓
     ┌─────┴─────┬────────────┬──────────────┐
     ↓           ↓            ↓              ↓
┌──────────┐ ┌──────────┐ ┌─────────┐ ┌───────────┐
│RandomFor-│ │ Ridge    │ │Polynomial│ │Evaluation│
│ estRegr. │ │Regression│ │Ridge    │ │Metrics   │
├──────────┤ ├──────────┤ ├─────────┤ ├───────────┤
│- n_ests: │ │- alpha:5 │ │- degree:│ │- RMSE    │
│  200     │ │- scaler  │ │  2      │ │- MSE     │
│- max_d:  │ │- (REQ)   │ │- alpha: │ │- R²      │
│  15      │ │          │ │  10     │ │          │
│- no      │ │Raw input │ │- scaler │ │Test RMSE:│
│  scaling │ │requires  │ │- (REQ)  │ │0.7775 *  │
│          │ │scaling   │ │         │ │0.7833    │
│Test RMSE:│ │          │ │Scaled   │ │0.8018    │
│0.7775 *  │ │Test RMSE:│ │input    │ │          │
│(BEST)    │ │0.8018    │ │requires │ │* = BEST  │
│          │ │          │ │scaling  │ │          │
│          │ │          │ │         │ │          │
│          │ │          │ │Test     │ │          │
│          │ │          │ │RMSE:    │ │          │
│          │ │          │ │0.7833   │ │          │
└──────────┘ └──────────┘ └─────────┘ └───────────┘
```

---

## 2. Sequence Diagram

```
User/System   DataLoader   FeatureEng   RegressionTrainer   Models   Storage
     │             │           │              │              │         │
     │─ train()───→│           │              │              │         │
     │             │           │              │              │         │
     │             │─ load_ratings_sample()──→│              │         │
     │             │← (50K ratings)           │              │         │
     │             │                          │              │         │
     │             │─ load_movies()──────────→│              │         │
     │             │← (movie data)            │              │         │
     │             │                          │              │         │
     │             │─ load_genome_scores()───→│              │         │
     │             │← (tag relevance)         │              │         │
     │             │                          │              │         │
     │             │─ merge_data()───────────→│              │         │
     │             │← (merged, 50K rows)      │              │         │
     │             │                          │              │         │
     │             │  extract_user_stats()────│              │         │
     │             │  extract_movie_stats()───│              │         │
     │             │  calculate_bias()────────│              │         │
     │             │  calculate_popularity()──│              │         │
     │             │  extract_temporal()──────│              │         │
     │             │  create_genre_dummies()──│              │         │
     │             │  build_feature_matrix()──│              │         │
     │             │← (X: 50K×37, y: 50K)    │              │         │
     │             │                          │              │         │
     │             │                   split_data()          │         │
     │             │← (X_train:40K×37, X_test:10K×37)       │         │
     │             │                          │              │         │
     │             │                   scale_features()      │         │
     │             │                   (Ridge + PolyRidge)   │         │
     │             │← (X_train_scaled, X_test_scaled)        │         │
     │             │                          │              │         │
     │             │                          │─ train RandomForest()  │
     │             │                          │               │        │
     │             │                          │ Random Forest │        │
     │             │                          │ learns: 200 trees      │
     │             │                          │               │        │
     │             │                          │← (RF trained) │        │
     │             │                          │               │        │
     │             │                          │─ train Ridge(alpha=5)  │
     │             │                          │               │        │
     │             │                          │ Ridge learns  │        │
     │             │                          │ weights       │        │
     │             │                          │               │        │
     │             │                          │← (Ridge trained)       │
     │             │                          │               │        │
     │             │                          │─ train PolyRidge()     │
     │             │                          │               │        │
     │             │                          │ PolyRidge     │        │
     │             │                          │ learns        │        │
     │             │                          │               │        │
     │             │                          │← (PolyRidge trained)   │
     │             │                          │               │        │
     │             │                          │─ evaluate_model()      │
     │             │                          │  X_test_pred = predict │
     │             │                          │  RMSE = sqrt(MSE)      │
     │             │                          │               │        │
     │             │                          │← (RMSE scores)        │
     │             │                          │               │        │
     │             │                          │               │        │
     │             │                          │─ save_models(path)     │
     │             │                          │               │────→ pkl files
     │             │                          │               │        │
     │←─ complete──────────────────────────────────────────────────────┤
     │
```

---

## 3. Activity Diagram

```
                          START
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Load Raw Data       │
                  │ ratings.csv (50K)   │
                  │ movies.csv          │
                  │ genome_scores.csv   │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Merge DataFrames    │
                  │ (ratings + movies + │
                  │  genome_scores)     │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Extract User Stats  │
                  │ (avg, std, min,     │
                  │  max, count)        │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Extract Movie Stats │
                  │ (avg, std, min,     │
                  │  max, count)        │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Calculate Bias      │
                  │ Features            │
                  │ (user_bias,         │
                  │  movie_bias,        │
                  │  interaction_bias)  │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Calculate           │
                  │ Popularity Features │
                  │ (norm + log)        │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Extract Temporal    │
                  │ Features            │
                  │ (year, month, DOW)  │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Create Genre        │
                  │ Dummies             │
                  │ (20 genres)         │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Build Feature       │
                  │ Matrix              │
                  │ X: (50K, 37)        │
                  │ y: (50K,)           │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Train/Test Split    │
                  │ (80/20, random=42)  │
                  └─────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ↓                   ↓                   ↓
   ┌─────────┐         ┌─────────┐       ┌──────────┐
   │Random   │         │Ridge    │       │PolyRidge │
   │Forest   │         │α=5      │       │deg=2,α=10│
   └─────────┘         └─────────┘       └──────────┘
        │                   │                   │
        │ No scaling        │ Scale             │ Scale
        │                   │ features          │ features
        │                   │                   │ + poly
        ↓                   ↓                   ↓
   ┌─────────┐         ┌─────────┐       ┌──────────┐
   │ Train   │         │ Train   │       │Train     │
   │ 200     │         │weights  │       │PolyRidge │
   │ trees   │         │         │       │          │
   └─────────┘         └─────────┘       └──────────┘
        │                   │                   │
        ↓                   ↓                   ↓
   ┌─────────┐         ┌─────────┐       ┌──────────┐
   │ Evaluate│         │Evaluate │       │Evaluate  │
   │RMSE:    │         │RMSE:    │       │RMSE:     │
   │0.7775 ✓ │         │0.8018   │       │0.7833    │
   │(BEST)   │         │         │       │          │
   └─────────┘         └─────────┘       └──────────┘
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Select Best Model   │
                  │ Random Forest       │
                  │ (0.7775 RMSE)       │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Save All Models     │
                  │ (.pkl files)        │
                  │ + Scalers           │
                  └─────────────────────┘
                            │
                            ↓
                          END
```

---

## 4. Component Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                      Regression System Architecture                  │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │              Data Layer                                    │    │
│  ├────────────────────────────────────────────────────────────┤    │
│  │  [ratings.csv]─┐                                          │    │
│  │  [movies.csv]──┼──→ [DataLoader]                          │    │
│  │  [genome..csv]─┘                                          │    │
│  └────────────────────────────────────────────────────────────┘    │
│                             │                                       │
│                             ↓                                       │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │           Preprocessing & Feature Layer                   │    │
│  ├────────────────────────────────────────────────────────────┤    │
│  │                                                            │    │
│  │  [DataMerging]                                            │    │
│  │       │                                                   │    │
│  │       ├──→ [UserStatistics]                              │    │
│  │       ├──→ [MovieStatistics]                             │    │
│  │       ├──→ [BiasCalculation]                             │    │
│  │       ├──→ [PopularityFeatures]                          │    │
│  │       ├──→ [TemporalExtraction]                          │    │
│  │       ├──→ [GenreDummies]                                │    │
│  │       └──→ [FeatureMatrix]  37 features per rating       │    │
│  │                                                            │    │
│  └────────────────────────────────────────────────────────────┘    │
│                             │                                       │
│                             ↓                                       │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │           Data Preparation Layer                          │    │
│  ├────────────────────────────────────────────────────────────┤    │
│  │                                                            │    │
│  │  [DataSplitter] ────→ X_train (40K×37)                    │    │
│  │  80% / 20%            X_test (10K×37)                     │    │
│  │  random_state=42      y_train (40K,)                      │    │
│  │                        y_test (10K,)                      │    │
│  │                                                            │    │
│  │  [FeatureScaler]      X_train_scaled                       │    │
│  │  (for Ridge/Poly)     X_test_scaled                        │    │
│  │                       (RF: no scaling)                     │    │
│  │                                                            │    │
│  └────────────────────────────────────────────────────────────┘    │
│                             │                                       │
│        ┌────────────────────┼────────────────────┐                │
│        ↓                    ↓                    ↓                │
│  ┌───────────────┐  ┌───────────────┐  ┌──────────────┐      │
│  │ Model Layer   │  │ Model Layer   │  │ Model Layer  │      │
│  ├───────────────┤  ├───────────────┤  ├──────────────┤      │
│  │ RandomForest  │  │ Ridge         │  │ PolyRidge    │      │
│  │ Regressor     │  │ Regression    │  │ Regression   │      │
│  │               │  │               │  │              │      │
│  │ n_ests: 200   │  │ alpha: 5      │  │ degree: 2    │      │
│  │ max_depth: 15 │  │ scaler: YES   │  │ alpha: 10    │      │
│  │ scaler: NO    │  │               │  │ scaler: YES  │      │
│  │               │  │               │  │              │      │
│  │ RMSE: 0.7775  │  │ RMSE: 0.8018  │  │ RMSE: 0.7833 │      │
│  └───────────────┘  └───────────────┘  └──────────────┘      │
│        │                   │                    │              │
│        └───────────────────┼────────────────────┘              │
│                            ↓                                   │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │           Model Evaluation & Persistence Layer             │ │
│  ├────────────────────────────────────────────────────────────┤ │
│  │                                                            │ │
│  │  [EvaluationMetrics]                                       │ │
│  │  RMSE, MSE, R²                                             │ │
│  │           │                                               │ │
│  │           ↓                                               │ │
│  │  [BestModelSelection]                                      │ │
│  │  → RandomForest (lowest RMSE)                              │ │
│  │           │                                               │ │
│  │           ↓                                               │ │
│  │  [ModelPersistence]                                        │ │
│  │  ├─ random_forest_best.pkl                                │ │
│  │  ├─ ridge_best.pkl (+ scaler)                             │ │
│  │  └─ polynomial_ridge_best.pkl (+ scaler)                  │ │
│  │                                                            │ │
│  └────────────────────────────────────────────────────────────┘ │
│                             │                                    │
│                             ↓                                    │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │      Storage/Cache Layer                                   │ │
│  ├────────────────────────────────────────────────────────────┤ │
│  │  [Models Directory]                                        │ │
│  │  backend/Features/Regression/models/                       │ │
│  │  ├─ random_forest_best.pkl (trained model)                │ │
│  │  ├─ ridge_best.pkl (model + scaler dict)                  │ │
│  │  └─ polynomial_ridge_best.pkl (model + scaler dict)       │ │
│  │                                                            │ │
│  └────────────────────────────────────────────────────────────┘ │
│                                                                  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 5. State Machine Diagram

```
                              START
                                │
                                ↓
                       ┌─────────────────┐
                       │   INITIALIZED   │
                       │ (ready to load  │
                       │      data)      │
                       └─────────────────┘
                                │
                    load_ratings_sample()
                                │
                                ↓
                       ┌─────────────────┐
                       │  DATA_LOADED    │
                       │ (50K ratings    │
                       │  in memory)     │
                       └─────────────────┘
                                │
                   merge + parse + aggregate
                                │
                                ↓
                       ┌─────────────────┐
                       │ FEATURES_       │
                       │ ENGINEERED      │
                       │ (37 features per│
                       │  rating ready)  │
                       └─────────────────┘
                                │
                          train_test_split()
                                │
                                ↓
                       ┌─────────────────┐
                       │ SPLIT_COMPLETE  │
                       │ (X_train, X_test│
                       │  y_train, y_test)
                       └─────────────────┘
                                │
                ┌───────────────┼───────────────┐
                │               │               │
          scale_features()  (No scaling)   scale_features()
          (Ridge path)    (RF path)      (PolyRidge path)
                │               │               │
                ↓               ↓               ↓
        ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
        │ RIDGE_       │ │ FOREST_      │ │ POLY_RIDGE_  │
        │ TRAINING     │ │ TRAINING     │ │ TRAINING     │
        │ (fitting     │ │ (fitting     │ │ (fitting poly│
        │  weights)    │ │  trees)      │ │  ridge)      │
        └──────────────┘ └──────────────┘ └──────────────┘
                │               │               │
          evaluate on test  evaluate on test evaluate on test
                │               │               │
                ↓               ↓               ↓
        ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
        │ RIDGE_       │ │ FOREST_      │ │ POLY_RIDGE_  │
        │ EVALUATED    │ │ EVALUATED    │ │ EVALUATED    │
        │ RMSE: 0.8018 │ │ RMSE: 0.7775 │ │ RMSE: 0.7833 │
        └──────────────┘ └──────────────┘ └──────────────┘
                │               │ ↑             │
                │               │ └─ BEST ──────┘
                │               │
                └───────────────┼───────────────┐
                                │
                                ↓
                       ┌─────────────────┐
                       │ MODEL_          │
                       │ SELECTED        │
                       │ (RandomForest   │
                       │  chosen as best)│
                       └─────────────────┘
                                │
                          save_models(path)
                                │
                                ↓
                       ┌─────────────────┐
                       │ PERSISTED       │
                       │ (.pkl files     │
                       │  saved to disk) │
                       └─────────────────┘
                                │
                                ↓
                       ┌─────────────────┐
                       │ LOADED_READY    │
                       │ (models in      │
                       │  memory for     │
                       │  inference)     │
                       └─────────────────┘
                                │
                   user_id, movie_id provided
                                │
                                ↓
                       ┌─────────────────┐
                       │ PREDICTING      │
                       │ (computing 37   │
                       │  features and   │
                       │  running model) │
                       └─────────────────┘
                                │
                                ↓
                       ┌─────────────────┐
                       │ PREDICTED       │
                       │ (rating returned│
                       │  to user)       │
                       └─────────────────┘
                                │
                                ↓
                              END

Legend:
─ Normal transition
↑ Feedback/comparison between models
```

---

## 6. Deployment Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                      Deployment Architecture                         │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌─────────────────────────────────┐                               │
│  │      Client Layer               │                               │
│  ├─────────────────────────────────┤                               │
│  │  ┌──────────────────────────────┐│                              │
│  │  │ Frontend (regression.html)   ││                              │
│  │  │ - User Input Form            ││                              │
│  │  │ - user_id, movie_id          ││                              │
│  │  │ - Model Selection Radio      ││                              │
│  │  │   ✓ Random Forest (RMSE:     ││                              │
│  │  │     0.7775) BEST             ││                              │
│  │  │   ○ Ridge (RMSE: 0.8018)     ││                              │
│  │  │   ○ PolyRidge (RMSE: 0.7833) ││                              │
│  │  │ - Result Display             ││                              │
│  │  └──────────────────────────────┘│                              │
│  │  │                              │                              │
│  │  │ HTTP POST:                   │                              │
│  │  │ /predict-rating-user-movie   │                              │
│  │  │ {user_id: 1, movie_id: 42,   │                              │
│  │  │  model: 'random_forest'}     │                              │
│  └─────────────────────────────────┘                               │
│           │                                                        │
│           │ JSON REST Requests/Responses (CORS enabled)           │
│           │                                                        │
│           ↓                                                        │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │      API Server Layer (FastAPI @ localhost:8888)        │   │
│  ├──────────────────────────────────────────────────────────┤   │
│  │                                                          │   │
│  │  ┌─────────────────────────────────────────────────┐   │   │
│  │  │ FastAPI Application                            │   │   │
│  │  ├─────────────────────────────────────────────────┤   │   │
│  │  │  Endpoint:                                      │   │   │
│  │  │  /predict-rating-user-movie (POST)              │   │   │
│  │  │    ├─ Extract user_id, movie_id, model_name    │   │   │
│  │  │    ├─ Load appropriate model                     │   │   │
│  │  │    └─ Call predict_rating()                      │   │   │
│  │  │                                                 │   │   │
│  │  └─────────────────────────────────────────────────┘   │   │
│  │           │                                             │   │
│  │           ↓                                             │   │
│  │  ┌─────────────────────────────────────────────────┐   │   │
│  │  │ Model Management & Feature Calculator          │   │   │
│  │  ├─────────────────────────────────────────────────┤   │   │
│  │  │                                                 │   │   │
│  │  │  predict_rating(user_id, movie_id, model):     │   │   │
│  │  │    1. Load user ratings from df_ratings        │   │   │
│  │  │    2. Load movie info from df_movies           │   │   │
│  │  │    3. Calculate 37 features:                   │   │   │
│  │  │       - User stats (5)                         │   │   │
│  │  │       - Movie stats (5)                        │   │   │
│  │  │       - Bias features (3)                      │   │   │
│  │  │       - Popularity (2)                         │   │   │
│  │  │       - Activity (1)                           │   │   │
│  │  │       - Interaction (1)                        │   │   │
│  │  │       - Genres (20)                            │   │   │
│  │  │    4. Apply scaler (if model requires)         │   │   │
│  │  │    5. Call model.predict()                     │   │   │
│  │  │    6. Return predicted_rating                  │   │   │
│  │  │                                                 │   │   │
│  │  │  load_models():                                │   │   │
│  │  │    ├─ Load random_forest_best.pkl              │   │   │
│  │  │    ├─ Load ridge_best.pkl (with scaler)        │   │   │
│  │  │    └─ Load poly_ridge_best.pkl (with scaler)   │   │   │
│  │  │                                                 │   │   │
│  │  └─────────────────────────────────────────────────┘   │   │
│  │           │                                             │   │
│  │           ↓                                             │   │
│  │  ┌─────────────────────────────────────────────────┐   │   │
│  │  │ Model Loading Layer                            │   │   │
│  │  ├─────────────────────────────────────────────────┤   │   │
│  │  │  reg_loaded = {                                │   │   │
│  │  │    'random_forest': model,                     │   │   │
│  │  │    'ridge': {model, scaler},                   │   │   │
│  │  │    'polynomial_ridge': {model, scaler}         │   │   │
│  │  │  }                                              │   │   │
│  │  │                                                 │   │   │
│  │  └─────────────────────────────────────────────────┘   │   │
│  │                                                          │   │
│  └──────────────────────────────────────────────────────────┘   │
│           │                                                       │
│           │ File System Access                                   │
│           │                                                       │
│           ↓                                                       │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │      Model & Data Layer (File System)                  │   │
│  ├──────────────────────────────────────────────────────────┤   │
│  │                                                          │   │
│  │  Data Files:                                            │   │
│  │  ├─ ratings.csv (cached in memory)                      │   │
│  │  ├─ movies.csv (cached in memory)                       │   │
│  │  └─ genome_scores.csv (cached in memory)                │   │
│  │                                                          │   │
│  │  Model Files:                                           │   │
│  │  ├─ random_forest_best.pkl                              │   │
│  │  ├─ ridge_best.pkl (model + scaler dict)                │   │
│  │  └─ polynomial_ridge_best.pkl (model + scaler dict)     │   │
│  │                                                          │   │
│  │  Path: backend/Features/Regression/models/              │   │
│  │                                                          │   │
│  └──────────────────────────────────────────────────────────┘   │
│           │                                                       │
│           │ Training Time (Batch)                                │
│           │                                                      │
│           ↓                                                       │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │      Training Pipeline (train.py)                       │   │
│  ├──────────────────────────────────────────────────────────┤   │
│  │  Execution: python train.py                            │   │
│  │  ├─ Load 50K sample of ratings                          │   │
│  │  ├─ Extract 37 features per rating                      │   │
│  │  ├─ Split 80/20                                         │   │
│  │  ├─ Train 3 models in parallel                          │   │
│  │  ├─ Evaluate RMSE on test set                           │   │
│  │  └─ Save best models (RandomForest)                     │   │
│  │                                                          │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 7. Use Case Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                      Regression System Use Cases                     │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│                 System: Regression Pipeline                         │
│                                                                      │
│  ┌────────────┐                                  ┌──────────────┐  │
│  │   End User │                                  │   ML Engineer│  │
│  │ (Frontend) │                                  │ (Development)│  │
│  └────────────┘                                  └──────────────┘  │
│        │                                                    │      │
│        │ ┌─────────────────────────────────────────┐      │      │
│        ├─┤      Use Case 1: Predict Rating        ├──────┤      │
│        │ └─────────────────────────────────────────┘      │      │
│        │    Actors: End User                              │      │
│        │    Precondition: Models trained                  │      │
│        │    Main Flow:                                    │      │
│        │    1. User enters user_id, movie_id              │      │
│        │    2. User selects model                         │      │
│        │    3. Frontend sends POST request                │      │
│        │    4. API calculates 37 features                 │      │
│        │    5. API applies scaler (if needed)             │      │
│        │    6. API calls model.predict()                  │      │
│        │    7. API returns predicted rating               │      │
│        │    8. Frontend displays prediction               │      │
│        │    Alternative Flow:                             │      │
│        │    - Invalid user_id → Show error                │      │
│        │    - Invalid movie_id → Show error               │      │
│        │    - Model not found → Use default               │      │
│        │    Postcondition: Rating predicted [0.5-5.0]     │      │
│        │                                                   │      │
│        │ ┌─────────────────────────────────────────┐      │      │
│        │ │   Use Case 2: Compare Models            │      │      │
│        │ └─────────────────────────────────────────┘      │      │
│        │    Actors: End User                              │      │
│        │    Precondition: Same user_id, movie_id          │      │
│        │    Main Flow:                                    │      │
│        │    1. Run prediction with RandomForest           │      │
│        │    2. Run prediction with Ridge                  │      │
│        │    3. Run prediction with PolyRidge              │      │
│        │    4. Display all 3 predictions                  │      │
│        │    5. Highlight best model (RMSE 0.7775)         │      │
│        │    Postcondition: User sees all predictions      │      │
│        │                                                   │      │
│        │ ┌─────────────────────────────────────────┐      │      │
│        │ │   Use Case 3: Export Predictions        │      │      │
│        │ └─────────────────────────────────────────┘      │      │
│        │    Actors: End User                              │      │
│        │    Precondition: Prediction generated            │      │
│        │    Main Flow:                                    │      │
│        │    1. Click "Export" button                       │      │
│        │    2. Predictions saved to CSV/JSON              │      │
│        │    3. File downloaded                            │      │
│        │    Postcondition: User has local copy            │      │
│        │                                                   │      │
│        │                                    ┌───────────┐ │      │
│        │                                    │ Use Case  │ │      │
│        │                                    │    4:    │ │      │
│        │                                    │ Train    │ │      │
│        │                                    │ Models   │ │      │
│        │                                    └───────────┘ │      │
│        │                                         ↑         │      │
│        │                                         │         │      │
│        │                                         └─────────┘      │
│        │                                                          │
│        │    Actors: ML Engineer                                  │
│        │    Precondition: New data available                     │
│        │    Main Flow:                                           │
│        │    1. Run python train.py                               │
│        │    2. Load 50K sample of ratings                        │
│        │    3. Extract 37 features per rating                    │
│        │    4. Split data 80/20                                  │
│        │    5. Train RandomForest (n_est=200)                    │
│        │    6. Train Ridge (alpha=5)                             │
│        │    7. Train PolyRidge (degree=2, alpha=10)              │
│        │    8. Evaluate RMSE on test set                         │
│        │    9. Select best model (lowest RMSE)                   │
│        │    10. Save models + scalers to .pkl                    │
│        │    Alternative Flow:                                    │
│        │    - Feature count mismatch → Error and stop            │
│        │    - Model training fails → Log and continue            │
│        │    - RMSE exceeds threshold → Alert engineer            │
│        │    Postcondition: Models saved, ready for deployment    │
│        │                                                          │
│        │    ┌──────────────────────────────────────┐             │
│        │    │  Use Case 5: Evaluate Models         │             │
│        │    └──────────────────────────────────────┘             │
│        │    Actors: ML Engineer                                  │
│        │    Precondition: Models trained                         │
│        │    Main Flow:                                           │
│        │    1. Load models from .pkl files                       │
│        │    2. Generate predictions on test set                  │
│        │    3. Calculate RMSE, MSE, R²                           │
│        │    4. Generate residual plots                           │
│        │    5. Display performance comparison                    │
│        │    6. Identify best model                               │
│        │    Postcondition: Metrics reported                      │
│        │                                                         │
│        │    ┌──────────────────────────────────────┐             │
│        │    │  Use Case 6: Monitor Performance     │             │
│        │    └──────────────────────────────────────┘             │
│        │    Actors: ML Engineer                                  │
│        │    Precondition: Models in production                   │
│        │    Main Flow:                                           │
│        │    1. Collect prediction errors over time               │
│        │    2. Track RMSE degradation                            │
│        │    3. Alert if RMSE exceeds threshold                   │
│        │    4. Recommend retraining if needed                    │
│        │    Postcondition: System performance tracked            │
│        │                                                         │
└──────────────────────────────────────────────────────────────────────┘

Relationships:
  - Predict Rating (basic use case)
  - Compare Models (extends Predict Rating)
  - Export Predictions (extends Predict Rating)
  - Train Models (standalone, development task)
  - Evaluate Models (follows Train Models)
  - Monitor Performance (follows deployment)
```

---

## PlantUML Source Code

### Class Diagram (PlantUML)
```plantuml
@startuml Regression_Class_Diagram
title Regression Pipeline - Class Diagram

package "Data Layer" {
    class RatingData {
        - userId: int
        - movieId: int
        - rating: float
        - timestamp: int
    }

    class MovieData {
        - movieId: int
        - title: str
        - genres: str
        - year: int
    }

    class GenomeScore {
        - movieId: int
        - tagId: int
        - relevance: float
    }
}

package "Processing Layer" {
    class DataLoader {
        + load_ratings_sample(n=50000): DataFrame
        + load_movies(): DataFrame
        + load_genome_scores(): DataFrame
        + merge_data(): DataFrame
    }

    class FeatureEngineering {
        + extract_user_stats(): dict
        + extract_movie_stats(): dict
        + calculate_bias_features(): array
        + calculate_popularity(): array
        + calculate_interaction(): array
        + create_genre_dummies(): array
        + extract_temporal_features(): array
        + build_feature_matrix(n=50000): (X, y)
    }

    class RegressionTrainer {
        - X_train: array (40K, 37)
        - X_test: array (10K, 37)
        - y_train: array (40K,)
        - y_test: array (10K,)
        - scaler: StandardScaler
        - random_state: int = 42
        + split_data(test_size=0.2)
        + scale_features(X): array
        + train_random_forest(): dict
        + train_ridge(alpha=5): dict
        + train_poly_ridge(degree=2, alpha=10): dict
        + evaluate_model(y_pred, y_test): RMSE
        + save_models(path): None
    }
}

package "Model Layer" {
    class RandomForestRegressor {
        - n_estimators: int = 200
        - max_depth: int = 15
        - min_samples_split: int = 5
        - min_samples_leaf: int = 2
        - max_features: str = 'sqrt'
        + predict(X): array
        + score(X, y): float
    }

    class RidgeRegression {
        - alpha: float = 5
        - scaler: StandardScaler (REQUIRED)
        + predict(X): array
        + score(X, y): float
    }

    class PolynomialRidge {
        - degree: int = 2
        - alpha: float = 10
        - scaler: StandardScaler (REQUIRED)
        - poly: PolynomialFeatures
        + predict(X): array
        + score(X, y): float
    }

    class EvaluationMetrics {
        + calculate_rmse(y_true, y_pred): float
        + calculate_mse(y_true, y_pred): float
        + calculate_r2(y_true, y_pred): float
    }
}

RatingData --> DataLoader
MovieData --> DataLoader
GenomeScore --> DataLoader
DataLoader --> FeatureEngineering
FeatureEngineering --> RegressionTrainer
RegressionTrainer --> RandomForestRegressor
RegressionTrainer --> RidgeRegression
RegressionTrainer --> PolynomialRidge
RandomForestRegressor --> EvaluationMetrics
RidgeRegression --> EvaluationMetrics
PolynomialRidge --> EvaluationMetrics

@enduml
```

### Sequence Diagram (PlantUML)
```plantuml
@startuml Regression_Sequence_Diagram
title Regression Pipeline - Sequence Diagram

actor User
participant DataLoader
participant FeatureEng as "Feature\nEngineering"
participant RegressionTrainer
participant RandomForest
participant Ridge
participant PolyRidge

User ->> RegressionTrainer: train()
RegressionTrainer ->> DataLoader: load_ratings_sample()
DataLoader -->> RegressionTrainer: 50K ratings

RegressionTrainer ->> DataLoader: load_movies()
DataLoader -->> RegressionTrainer: movie data

RegressionTrainer ->> DataLoader: load_genome_scores()
DataLoader -->> RegressionTrainer: tag relevance

RegressionTrainer ->> FeatureEng: merge_data()
FeatureEng -->> RegressionTrainer: merged DataFrame

FeatureEng ->> FeatureEng: extract_user_stats()
FeatureEng ->> FeatureEng: extract_movie_stats()
FeatureEng ->> FeatureEng: calculate_bias()
FeatureEng ->> FeatureEng: calculate_popularity()
FeatureEng ->> FeatureEng: extract_temporal()
FeatureEng ->> FeatureEng: create_genre_dummies()

RegressionTrainer ->> FeatureEng: build_feature_matrix()
FeatureEng -->> RegressionTrainer: X(50K×37), y(50K)

RegressionTrainer ->> RegressionTrainer: split_data()
RegressionTrainer ->> RegressionTrainer: scale_features()

RegressionTrainer ->> RandomForest: fit(X_train, y_train)
RandomForest -->> RegressionTrainer: trained model

RegressionTrainer ->> Ridge: fit(X_train_scaled, y_train)
Ridge -->> RegressionTrainer: trained model

RegressionTrainer ->> PolyRidge: fit(X_train_scaled, y_train)
PolyRidge -->> RegressionTrainer: trained model

RegressionTrainer ->> RandomForest: predict(X_test)
RandomForest -->> RegressionTrainer: predictions

RegressionTrainer ->> Ridge: predict(X_test_scaled)
Ridge -->> RegressionTrainer: predictions

RegressionTrainer ->> PolyRidge: predict(X_test_scaled)
PolyRidge -->> RegressionTrainer: predictions

RegressionTrainer ->> RegressionTrainer: evaluate_model()

RegressionTrainer ->> RegressionTrainer: save_models()

RegressionTrainer -->> User: Training complete!

@enduml
```

---

This documentation provides a complete technical understanding of the Regression Pipeline with visual representations of its architecture, data flow, and operations.
