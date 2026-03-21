# Clustering Pipeline - UML Diagrams

## 1. Class Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        Data Layer                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌────────────────────┐  ┌─────────────────┐                  │
│  │  RatingData        │  │  MovieData      │                  │
│  ├────────────────────┤  ├─────────────────┤                  │
│  │ - userId: int      │  │ - movieId: int  │                  │
│  │ - movieId: int     │  │ - title: str    │                  │
│  │ - rating: float    │  │ - genres: str   │                  │
│  │ - timestamp: int   │  │                 │                  │
│  └────────────────────┘  └─────────────────┘                  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
           │                    │
           ↓                    ↓
┌─────────────────────────────────────────────────────────────────┐
│                    DataLoader                                   │
├─────────────────────────────────────────────────────────────────┤
│ + load_ratings_sample(n=5000): DataFrame                        │
│ + load_movies(): DataFrame                                      │
│ + merge_data(): DataFrame                                       │
└─────────────────────────────────────────────────────────────────┘
           │
           ↓
┌─────────────────────────────────────────────────────────────────┐
│                   FeatureEngineering                             │
├─────────────────────────────────────────────────────────────────┤
│ + parse_genres(): list                                          │
│ + extract_genre_features(): dict                                │
│ + extract_user_stats(): dict                                    │
│ + build_feature_matrix(): array                                 │
│                                                                 │
│ Output: 22 features per user                                   │
│  [genre_avgs(20) + user_stats(2)]                              │
└─────────────────────────────────────────────────────────────────┘
           │
           ↓
┌─────────────────────────────────────────────────────────────────┐
│               ClusteringTrainer                                  │
├─────────────────────────────────────────────────────────────────┤
│ - X: array (33 users, 22)                                       │
│ - X_scaled: array (33, 22)                                      │
│ - scaler: StandardScaler                                        │
│ - random_state: int = 42                                        │
│                                                                 │
│ + normalize_features()                                          │
│ + train_kmeans(n_clusters=4): dict                              │
│ + train_dbscan(eps=3.5, min_samples=5): dict                    │
│ + train_pca(n_components=2): dict                               │
│ + evaluate_clustering(): dict                                   │
│ + save_models(path): None                                       │
└─────────────────────────────────────────────────────────────────┘
           │
           ↓
     ┌─────┴──────┬────────────┬────────────┐
     ↓            ↓            ↓            ↓
┌──────────┐ ┌──────────┐ ┌────────┐ ┌──────────┐
│KMeans    │ │DBSCAN    │ │PCA     │ │Evaluation│
│Clustering│ │Clustering│ │Viz     │ │Metrics   │
├──────────┤ ├──────────┤ ├────────┤ ├──────────┤
│- n_clust:│ │- eps:    │ │- n_comp│ │- Silh   │
│  4       │ │  3.5     │ │  2     │ │  coeff  │
│- n_init: │ │- min_smp:│ │- scale │ │- Davies │
│  10      │ │  5       │ │  (auto)│ │  Bouldin│
│- init:   │ │- metric: │ │- expl. │ │- Calinski│
│  k-means+│ │  eucl.   │ │  var:  │ │         │
│          │ │          │ │  31.66%│ │Test     │
│- random_ │ │Output:   │ │  +     │ │Silh:    │
│  state:42│ │Clusters: │ │ 19.60% │ │0.45     │
│          │ │-1=noise  │ │        │ │         │
│Output:   │ │0=main    │ │Output: │ │DB Index:│
│Clusters: │ │          │ │X_pca   │ │1.23     │
│0-3       │ │Dist:     │ │(33, 2) │ │         │
│(22,7,3,1)│ │0=18, -1= │ │        │ │         │
│          │ │15        │ │        │ │         │
└──────────┘ └──────────┘ └────────┘ └──────────┘
```

---

## 2. Sequence Diagram

```
User/System   DataLoader   FeatureEng   ClusteringTrainer   Models   Storage
     │             │           │              │              │         │
     │─ train()───→│           │              │              │         │
     │             │           │              │              │         │
     │             │─ load_ratings_sample()──→│              │         │
     │             │← (5K ratings)            │              │         │
     │             │                          │              │         │
     │             │─ load_movies()──────────→│              │         │
     │             │← (movie data with genres)│              │         │
     │             │                          │              │         │
     │             │─ merge_data()───────────→│              │         │
     │             │← (merged, 5K rows)       │              │         │
     │             │                          │              │         │
     │             │  parse_genres()──────────│              │         │
     │             │  extract_genre_features()│              │         │
     │             │  extract_user_stats()────│              │         │
     │             │  build_feature_matrix()──│              │         │
     │             │← (X: 33×22, unique users)│              │         │
     │             │                          │              │         │
     │             │                   normalize_features()  │         │
     │             │← (X_scaled: 33×22)       │              │         │
     │             │                          │              │         │
     │             │                          │─ train_kmeans()        │
     │             │                          │ (n_clusters=4)         │
     │             │                          │   KMeans learns        │
     │             │                          │   4 centers            │
     │             │                          │               │        │
     │             │                          │← (KMeans model)        │
     │             │                          │               │        │
     │             │                          │─ train_dbscan()        │
     │             │                          │ (eps=3.5, min=5)       │
     │             │                          │   DBSCAN finds         │
     │             │                          │   dense clusters       │
     │             │                          │               │        │
     │             │                          │← (DBSCAN model)        │
     │             │                          │               │        │
     │             │                          │─ train_pca()          │
     │             │                          │ (n_components=2)       │
     │             │                          │   PCA learns           │
     │             │                          │   2D projection        │
     │             │                          │               │        │
     │             │                          │← (PCA model)           │
     │             │                          │               │        │
     │             │                          │─ evaluate_clustering() │
     │             │                          │  silhouette_score()    │
     │             │                          │  davies_bouldin()      │
     │             │                          │  calinski_harabasz()   │
     │             │                          │               │        │
     │             │                          │← (metrics)             │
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
                  │ ratings.csv (5K)    │
                  │ movies.csv          │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Merge DataFrames    │
                  │ (ratings + movies)  │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Parse Genre Strings │
                  │ "Action|Thriller"   │
                  │ → ["Action", ...]   │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Extract Genre       │
                  │ Features            │
                  │ (20 genre avgs)     │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Extract User Stats  │
                  │ (avg_rating,        │
                  │  movie_count)       │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Build Feature       │
                  │ Matrix              │
                  │ X: (33, 22)         │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Normalize Features  │
                  │ (StandardScaler)    │
                  └─────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ↓                   ↓                   ↓
   ┌─────────┐         ┌─────────┐       ┌──────────┐
   │KMeans   │         │DBSCAN   │       │PCA       │
   │n=4      │         │eps=3.5  │       │n_comp=2  │
   └─────────┘         └─────────┘       └──────────┘
        │                   │                   │
        ↓                   ↓                   ↓
   ┌─────────┐         ┌─────────┐       ┌──────────┐
   │ Train   │         │ Train   │       │Transform │
   │ 4       │         │ density │       │ to 2D    │
   │ clusters│         │ based   │       │          │
   └─────────┘         └─────────┘       └──────────┘
        │                   │                   │
        ↓                   ↓                   ↓
   ┌─────────┐         ┌─────────┐       ┌──────────┐
   │ Output: │         │ Output: │       │Output:   │
   │Clusters:│         │Clusters:│       │X_pca     │
   │0-3      │         │-1=15    │       │(33, 2)   │
   │(22,7,3,1)          │0=18     │       │          │
   └─────────┘         └─────────┘       └──────────┘
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Evaluate Metrics    │
                  │ Silhouette: 0.45    │
                  │ Davies-Bouldin: 1.23│
                  │ Calinski-Harabasz   │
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
│                      Clustering System Architecture                  │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │              Data Layer                                    │    │
│  ├────────────────────────────────────────────────────────────┤    │
│  │  [ratings.csv]─┐                                          │    │
│  │  [movies.csv]──┼──→ [DataLoader]                          │    │
│  │                ┘                                          │    │
│  └────────────────────────────────────────────────────────────┘    │
│                             │                                       │
│                             ↓                                       │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │           Preprocessing & Feature Layer                   │    │
│  ├────────────────────────────────────────────────────────────┤    │
│  │                                                            │    │
│  │  [DataMerging]                                            │    │
│  │       │                                                   │    │
│  │       ├──→ [GenreParsing]                                │    │
│  │       ├──→ [GenreFeatures]      20 genre averages        │    │
│  │       ├──→ [UserStatistics]     2 user features          │    │
│  │       └──→ [FeatureMatrix]      22 features per user    │    │
│  │                                                            │    │
│  └────────────────────────────────────────────────────────────┘    │
│                             │                                       │
│                             ↓                                       │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │           Feature Normalization Layer                      │    │
│  ├────────────────────────────────────────────────────────────┤    │
│  │                                                            │    │
│  │  [StandardScaler]                                         │    │
│  │  (X - mean) / std                                         │    │
│  │  X_scaled: (33, 22)                                       │    │
│  │                                                            │    │
│  └────────────────────────────────────────────────────────────┘    │
│                             │                                       │
│        ┌────────────────────┼─────────────────────┐               │
│        ↓                    ↓                     ↓               │
│  ┌───────────────┐  ┌───────────────┐  ┌──────────────┐      │
│  │ Model Layer   │  │ Model Layer   │  │ Model Layer  │      │
│  │               │  │               │  │              │      │
│  │ KMeans        │  │ DBSCAN        │  │ PCA          │      │
│  │ Clustering    │  │ Clustering    │  │ (Visualization)
│  │               │  │               │  │              │      │
│  │ n_clusters: 4 │  │ eps: 3.5      │  │ n_comp: 2    │      │
│  │ n_init: 10    │  │ min_smp: 5    │  │ scale: auto  │      │
│  │ random_st: 42 │  │ metric: eucl   │  │ explained var:
│  │               │  │               │  │ 31.66% + 19.6│      │
│  │ Output:       │  │ Output:       │  │              │      │
│  │ Clusters 0-3  │  │ Noise: -1     │  │ X_pca (33, 2)│      │
│  │ (22,7,3,1)    │  │ Main: 0 (18)  │  │              │      │
│  └───────────────┘  └───────────────┘  └──────────────┘      │
│        │                   │                     │             │
│        └───────────────────┼─────────────────────┘             │
│                            ↓                                   │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │           Model Evaluation & Persistence Layer             │ │
│  ├────────────────────────────────────────────────────────────┤ │
│  │                                                            │ │
│  │  [EvaluationMetrics]                                       │ │
│  │  ├─ Silhouette Coefficient: 0.45                           │ │
│  │  ├─ Davies-Bouldin Index: 1.23                             │ │
│  │  └─ Calinski-Harabasz Score                                │ │
│  │           │                                               │ │
│  │           ↓                                               │ │
│  │  [ModelPersistence]                                        │ │
│  │  ├─ kmeans_best.pkl                                        │ │
│  │  ├─ dbscan_best.pkl                                        │ │
│  │  └─ pca_visualization.pkl (includes X_pca)                 │ │
│  │                                                            │ │
│  └────────────────────────────────────────────────────────────┘ │
│                             │                                    │
│                             ↓                                    │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │      Storage/Cache Layer                                   │ │
│  ├────────────────────────────────────────────────────────────┤ │
│  │  [Models Directory]                                        │ │
│  │  backend/Features/Clustering/models/                       │ │
│  │  ├─ kmeans_best.pkl (model + scaler dict)                  │ │
│  │  ├─ dbscan_best.pkl (model + scaler dict)                  │ │
│  │  └─ pca_visualization.pkl (model + X_pca)                  │ │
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
                       │ (5K ratings     │
                       │  in memory)     │
                       └─────────────────┘
                                │
                   merge + parse genres
                                │
                                ↓
                       ┌─────────────────┐
                       │ FEATURES_       │
                       │ ENGINEERED      │
                       │ (22 features per│
                       │  unique user)   │
                       └─────────────────┘
                                │
                      normalize_features()
                                │
                                ↓
                       ┌─────────────────┐
                       │ NORMALIZED      │
                       │ (StandardScaler │
                       │  applied)       │
                       └─────────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        │                       │                       │
    train_kmeans()         train_dbscan()          train_pca()
        │                       │                       │
        ↓                       ↓                       ↓
  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐
  │ KMEANS_      │      │ DBSCAN_      │      │ PCA_         │
  │ TRAINING     │      │ TRAINING     │      │ TRAINING     │
  │ (fitting     │      │ (finding     │      │ (reducing to │
  │  4 centers)  │      │  density)    │      │  2D)         │
  └──────────────┘      └──────────────┘      └──────────────┘
        │                       │                       │
  evaluate on data         evaluate on data        transform data
        │                       │                       │
        ↓                       ↓                       ↓
  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐
  │ KMEANS_      │      │ DBSCAN_      │      │ PCA_         │
  │ EVALUATED    │      │ EVALUATED    │      │ FITTED       │
  │ Silh: 0.45   │      │ Silh: varies │      │ Variance:    │
  │ Dist: 0-3    │      │ Noise: -1    │      │ 51.26%       │
  │ (22,7,3,1)   │      │ Dist: 0, -1  │      │ X_pca ready  │
  └──────────────┘      └──────────────┘      └──────────────┘
        │                       │                       │
        └───────────────────────┼───────────────────────┘
                                │
                                ↓
                       ┌─────────────────┐
                       │ MODELS_         │
                       │ EVALUATED       │
                       │ (all metrics    │
                       │  computed)      │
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
                   user_id provided for analysis
                                │
                                ↓
                       ┌─────────────────┐
                       │ PREDICTING      │
                       │ (computing 22   │
                       │  features and   │
                       │  running model) │
                       └─────────────────┘
                                │
                                ↓
                       ┌─────────────────┐
                       │ PREDICTED       │
                       │ (cluster        │
                       │  assignment     │
                       │  returned)      │
                       └─────────────────┘
                                │
                                ↓
                              END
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
│  │  │ Frontend (clustering.html)   ││                              │
│  │  │ - User Input Form            ││                              │
│  │  │ - user_id selector           ││                              │
│  │  │ - Model Selection Radio      ││                              │
│  │  │   ✓ K-Means (Cluster 0-3)    ││                              │
│  │  │   ○ DBSCAN (with noise: -1)  ││                              │
│  │  │ - Result Display             ││                              │
│  │  │   Cluster assignment         ││                              │
│  │  │   Cluster characteristics    ││                              │
│  │  │ - PCA 2D Visualization       ││                              │
│  │  └──────────────────────────────┘│                              │
│  │  │                              │                              │
│  │  │ HTTP POST:                   │                              │
│  │  │ /analyze-user-clustering     │                              │
│  │  │ {user_id: 1,                 │                              │
│  │  │  model: 'kmeans'}            │                              │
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
│  │  │  /analyze-user-clustering (POST)                │   │   │
│  │  │    ├─ Extract user_id, model_name              │   │   │
│  │  │    ├─ Load appropriate model                     │   │   │
│  │  │    └─ Call predict_cluster()                     │   │   │
│  │  │                                                 │   │   │
│  │  └─────────────────────────────────────────────────┘   │   │
│  │           │                                             │   │
│  │           ↓                                             │   │
│  │  ┌─────────────────────────────────────────────────┐   │   │
│  │  │ Model Management & Feature Calculator          │   │   │
│  │  ├─────────────────────────────────────────────────┤   │   │
│  │  │                                                 │   │   │
│  │  │  predict_cluster(user_id, model):              │   │   │
│  │  │    1. Load user ratings from df_ratings        │   │   │
│  │  │    2. Load movie info from df_movies           │   │   │
│  │  │    3. Calculate 22 features:                   │   │   │
│  │  │       - Genre averages (20)                    │   │   │
│  │  │       - User statistics (2)                    │   │   │
│  │  │    4. Apply scaler                             │   │   │
│  │  │    5. Call model.predict()                     │   │   │
│  │  │    6. Return cluster assignment                │   │   │
│  │  │                                                 │   │   │
│  │  │  load_models():                                │   │   │
│  │  │    ├─ Load kmeans_best.pkl (with scaler)       │   │   │
│  │  │    ├─ Load dbscan_best.pkl (with scaler)       │   │   │
│  │  │    └─ Load pca_visualization.pkl               │   │   │
│  │  │                                                 │   │   │
│  │  │  predict_pca(X):                               │   │   │
│  │  │    1. Apply PCA transformation                 │   │   │
│  │  │    2. Return 2D coordinates for visualization  │   │   │
│  │  │                                                 │   │   │
│  │  └─────────────────────────────────────────────────┘   │   │
│  │           │                                             │   │
│  │           ↓                                             │   │
│  │  ┌─────────────────────────────────────────────────┐   │   │
│  │  │ Model Loading Layer                            │   │   │
│  │  ├─────────────────────────────────────────────────┤   │   │
│  │  │  clust_loaded = {                              │   │   │
│  │  │    'kmeans': {model, scaler},                  │   │   │
│  │  │    'dbscan': {model, scaler},                  │   │   │
│  │  │    'pca': {model, X_pca}                       │   │   │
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
│  │  └─ movies.csv (cached in memory)                       │   │
│  │                                                          │   │
│  │  Model Files:                                           │   │
│  │  ├─ kmeans_best.pkl (model + scaler dict)               │   │
│  │  ├─ dbscan_best.pkl (model + scaler dict)               │   │
│  │  └─ pca_visualization.pkl (model + X_pca)               │   │
│  │                                                          │   │
│  │  Path: backend/Features/Clustering/models/              │   │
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
│  │  ├─ Load 5K sample of ratings                           │   │
│  │  ├─ Extract 22 features per unique user                 │   │
│  │  ├─ Normalize features with StandardScaler              │   │
│  │  ├─ Train KMeans (n_clusters=4)                         │   │
│  │  ├─ Train DBSCAN (eps=3.5, min_samples=5)               │   │
│  │  ├─ Train PCA (n_components=2)                          │   │
│  │  ├─ Evaluate all models                                 │   │
│  │  └─ Save all models with scaler                         │   │
│  │                                                          │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 7. Use Case Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                      Clustering System Use Cases                     │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│                 System: Clustering Pipeline                         │
│                                                                      │
│  ┌────────────┐                                  ┌──────────────┐  │
│  │   End User │                                  │   ML Engineer│  │
│  │ (Frontend) │                                  │ (Development)│  │
│  └────────────┘                                  └──────────────┘  │
│        │                                                    │      │
│        │ ┌─────────────────────────────────────────┐      │      │
│        ├─┤   Use Case 1: Analyze User Cluster    ├──────┤      │
│        │ └─────────────────────────────────────────┘      │      │
│        │    Actors: End User                              │      │
│        │    Precondition: Models trained                  │      │
│        │    Main Flow:                                    │      │
│        │    1. User enters user_id                        │      │
│        │    2. User selects model (KMeans/DBSCAN)         │      │
│        │    3. Frontend sends POST request                │      │
│        │    4. API calculates 22 features                 │      │
│        │    5. API applies scaler                         │      │
│        │    6. API calls model.predict()                  │      │
│        │    7. API returns cluster assignment             │      │
│        │    8. Frontend displays cluster info             │      │
│        │    Alternative Flow:                             │      │
│        │    - Invalid user_id → Show error                │      │
│        │    - Model not found → Use default               │      │
│        │    Postcondition: User clustered                 │      │
│        │                                                   │      │
│        │ ┌─────────────────────────────────────────┐      │      │
│        │ │  Use Case 2: Visualize Clusters (2D)   │      │      │
│        │ └─────────────────────────────────────────┘      │      │
│        │    Actors: End User                              │      │
│        │    Precondition: PCA model trained               │      │
│        │    Main Flow:                                    │      │
│        │    1. Request cluster visualization              │      │
│        │    2. API loads PCA model                        │      │
│        │    3. API transforms data to 2D                  │      │
│        │    4. Return scatter plot coordinates            │      │
│        │    5. Frontend renders 2D plot                   │      │
│        │    Postcondition: Visual cluster display         │      │
│        │                                                   │      │
│        │ ┌─────────────────────────────────────────┐      │      │
│        │ │  Use Case 3: Compare Clustering Methods │      │      │
│        │ └─────────────────────────────────────────┘      │      │
│        │    Actors: End User                              │      │
│        │    Precondition: Same user_id                    │      │
│        │    Main Flow:                                    │      │
│        │    1. Get KMeans clustering                      │      │
│        │    2. Get DBSCAN clustering                      │      │
│        │    3. Display side-by-side results               │      │
│        │    4. Show metrics for comparison                │      │
│        │    Alternative Flow:                             │      │
│        │    - DBSCAN assigns noise → Show -1 label        │      │
│        │    Postcondition: Methods compared               │      │
│        │                                                   │      │
│        │ ┌─────────────────────────────────────────┐      │      │
│        │ │  Use Case 4: Export Cluster Analysis   │      │      │
│        │ └─────────────────────────────────────────┘      │      │
│        │    Actors: End User                              │      │
│        │    Precondition: Analysis complete               │      │
│        │    Main Flow:                                    │      │
│        │    1. Click "Export" button                       │      │
│        │    2. Cluster assignments saved                  │      │
│        │    3. Visualization saved as PNG                 │      │
│        │    4. Report generated as PDF                    │      │
│        │    5. Files downloaded                           │      │
│        │    Postcondition: User has local copy            │      │
│        │                                                   │      │
│        │                                    ┌───────────┐ │      │
│        │                                    │ Use Case  │ │      │
│        │                                    │    5:    │ │      │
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
│        │    2. Load 5K sample of ratings                         │
│        │    3. Extract 22 features per unique user               │
│        │    4. Normalize with StandardScaler                     │
│        │    5. Train KMeans (n_clusters=4)                       │
│        │    6. Train DBSCAN (eps=3.5, min_samples=5)             │
│        │    7. Train PCA (n_components=2)                        │
│        │    8. Evaluate with silhouette, Davies-Bouldin, etc     │
│        │    9. Save models + scalers to .pkl                     │
│        │    Alternative Flow:                                    │
│        │    - Feature count mismatch → Error and stop            │
│        │    - Model training fails → Log and continue            │
│        │    - Silhouette < threshold → Alert engineer            │
│        │    Postcondition: Models saved, ready for deployment    │
│        │                                                          │
│        │    ┌──────────────────────────────────────┐             │
│        │    │  Use Case 6: Analyze Cluster Quality │             │
│        │    └──────────────────────────────────────┘             │
│        │    Actors: ML Engineer                                  │
│        │    Precondition: Models trained                         │
│        │    Main Flow:                                           │
│        │    1. Load clustering models                            │
│        │    2. Calculate silhouette coefficient                  │
│        │    3. Calculate Davies-Bouldin index                    │
│        │    4. Calculate Calinski-Harabasz score                 │
│        │    5. Generate heatmaps and dendrograms                 │
│        │    6. Display quality metrics                           │
│        │    Postcondition: Quality metrics reported              │
│        │                                                         │
│        │    ┌──────────────────────────────────────┐             │
│        │    │  Use Case 7: Interpret Clusters      │             │
│        │    └──────────────────────────────────────┘             │
│        │    Actors: ML Engineer                                  │
│        │    Precondition: Clustering complete                    │
│        │    Main Flow:                                           │
│        │    1. Load cluster assignments                          │
│        │    2. Calculate cluster centers                         │
│        │    3. Identify feature characteristics per cluster      │
│        │    4. Name/label clusters meaningfully                  │
│        │    5. Create documentation                             │
│        │    Postcondition: Clusters interpreted & documented     │
│        │                                                         │
└──────────────────────────────────────────────────────────────────────┘

Relationships:
  - Analyze User Cluster (basic use case)
  - Visualize Clusters (extends Analyze)
  - Compare Methods (extends Analyze)
  - Export Analysis (extends Analyze)
  - Train Models (standalone, development task)
  - Analyze Quality (follows Train)
  - Interpret Clusters (follows Analysis)
```

---

## PlantUML Source Code

### Class Diagram (PlantUML)
```plantuml
@startuml Clustering_Class_Diagram
title Clustering Pipeline - Class Diagram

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
    }
}

package "Processing Layer" {
    class DataLoader {
        + load_ratings_sample(n=5000): DataFrame
        + load_movies(): DataFrame
        + merge_data(): DataFrame
    }

    class FeatureEngineering {
        + parse_genres(): list
        + extract_genre_features(): dict
        + extract_user_stats(): dict
        + build_feature_matrix(): array
    }

    class ClusteringTrainer {
        - X: array (33 users, 22)
        - X_scaled: array (33, 22)
        - scaler: StandardScaler
        - random_state: int = 42
        + normalize_features()
        + train_kmeans(n_clusters=4): dict
        + train_dbscan(eps=3.5, min_samples=5): dict
        + train_pca(n_components=2): dict
        + evaluate_clustering(): dict
        + save_models(path): None
    }
}

package "Model Layer" {
    class KMeans {
        - n_clusters: int = 4
        - n_init: int = 10
        - init: str = 'k-means++'
        - random_state: int = 42
        + predict(X): array
        + fit(X): self
    }

    class DBSCAN {
        - eps: float = 3.5
        - min_samples: int = 5
        - metric: str = 'euclidean'
        + fit_predict(X): array
    }

    class PCA {
        - n_components: int = 2
        - scale: bool = True
        + fit_transform(X): array
        + transform(X): array
    }

    class EvaluationMetrics {
        + silhouette_score(X, labels): float
        + davies_bouldin_score(X, labels): float
        + calinski_harabasz_score(X, labels): float
    }
}

RatingData --> DataLoader
MovieData --> DataLoader
DataLoader --> FeatureEngineering
FeatureEngineering --> ClusteringTrainer
ClusteringTrainer --> KMeans
ClusteringTrainer --> DBSCAN
ClusteringTrainer --> PCA
KMeans --> EvaluationMetrics
DBSCAN --> EvaluationMetrics
PCA --> EvaluationMetrics

@enduml
```

---

This documentation provides a complete technical understanding of the Clustering Pipeline with visual representations of its architecture, data flow, algorithms, and operations.
