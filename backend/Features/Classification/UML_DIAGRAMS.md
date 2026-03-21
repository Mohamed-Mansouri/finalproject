# Classification Pipeline - UML Diagrams

## 1. Class Diagram - Data Structures

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         CLASSIFICATION SYSTEM                           │
└─────────────────────────────────────────────────────────────────────────┘

┌──────────────────────┐
│    DataLoader        │
├──────────────────────┤
│ - ratings: DataFrame │
│ - movies: DataFrame  │
│ - genome: DataFrame  │
├──────────────────────┤
│ + load_ratings()     │
│ + load_movies()      │
│ + load_genome()      │
└──────────────────────┘
         △
         │
         │ loads
         │
┌────────┴──────────────────────────┐
│                                    │
▼                                    ▼
┌──────────────────────┐    ┌──────────────────────┐
│  RatingData          │    │    MovieData         │
├──────────────────────┤    ├──────────────────────┤
│ - userId: int        │    │ - movieId: int       │
│ - movieId: int       │    │ - title: str         │
│ - rating: float      │    │ - genres: list[str]  │
│ - timestamp: int     │    │ - popularity: int    │
├──────────────────────┤    ├──────────────────────┤
│ + merge(MovieData)   │    │ + get_genres()       │
│ + filter_by_user()   │    │ + get_popularity()   │
└──────────────────────┘    └──────────────────────┘

         △                           △
         │                           │
         │ composes                  │ composes
         │                           │
┌────────┴───────────────────────────┴──────────┐
│                                                │
▼                                                ▼
┌──────────────────────────┐      ┌──────────────────────────┐
│  UserFeatures (44)       │      │   GenomeScore            │
├──────────────────────────┤      ├──────────────────────────┤
│ - genre_avg: float[20]   │      │ - movieId: int           │
│ - genre_prop: float[20]  │      │ - relevance: float       │
│ - user_avg: float        │      │ - tagId: int             │
│ - user_count: float      │      ├──────────────────────────┤
│ - popularity: float      │      │ + aggregate_by_movie()   │
│ - tag_score: float       │      └──────────────────────────┘
├──────────────────────────┤
│ + calculate_features()   │
│ + get_target_genre()     │
│ + to_numpy_array()       │
└──────────────────────────┘

         △
         │ generates
         │
┌────────┴────────────────────────┐
│                                  │
▼                                  ▼
┌──────────────────────┐  ┌──────────────────────┐
│   TrainingData       │  │   ClassificationModel│
├──────────────────────┤  ├──────────────────────┤
│ - X_train: array     │  │ - model_type: str    │
│ - X_test: array      │  │ - hyperparams: dict  │
│ - y_train: array     │  │ - accuracy: float    │
│ - y_test: array      │  ├──────────────────────┤
├──────────────────────┤  │ + fit(X, y)          │
│ + train_test_split() │  │ + predict(X)         │
│ + get_metrics()      │  │ + save_model()       │
└──────────────────────┘  └──────────────────────┘

         △
         │ evaluates
         │
┌────────┴──────────────────────────────────────┐
│                                               │
▼                 ▼                     ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│ XGBoost      │ │ SVM          │ │ KNN          │
│ 94.20%       │ │ 93.00%       │ │ 68.60%       │
├──────────────┤ ├──────────────┤ ├──────────────┤
│ + fit()      │ │ + fit()      │ │ + fit()      │
│ + predict()  │ │ + predict()  │ │ + predict()  │
└──────────────┘ │ + scaler     │ │ + scaler     │
                 └──────────────┘ └──────────────┘
```

---

## 2. Sequence Diagram - Training Pipeline

```
User              Pipeline            DataLoader        FeatureEng          Models
 │                  │                     │                 │                 │
 │ train()          │                     │                 │                 │
 ├─────────────────>│                     │                 │                 │
 │                  │ load_data()         │                 │                 │
 │                  ├────────────────────>│                 │                 │
 │                  │<──── ratings(300K)──┤                 │                 │
 │                  │<──── movies  ───────┤                 │                 │
 │                  │<──── genome ────────┤                 │                 │
 │                  │                     │                 │                 │
 │                  │ merge_data()        │                 │                 │
 │                  ├─────────────────────────────────────>│                 │
 │                  │<───── merged_data ──────────────────┤│                 │
 │                  │                     │                 │                 │
 │                  │ calculate_features()│                 │                 │
 │                  ├─────────────────────────────────────>│                 │
 │                  │<───── X(2069,44) ──────────────────┤│                 │
 │                  │<───── y(2069,) ───────────────────┤│                 │
 │                  │                     │                 │                 │
 │                  │ train_test_split()  │                 │                 │
 │                  ├─────────────────────────────────────>│                 │
 │                  │<───── X_train, X_test ──────────────┤│                 │
 │                  │<───── y_train, y_test ──────────────┤│                 │
 │                  │                     │                 │                 │
 │                  │ gridSearch(XGBoost) │                 │                 │
 │                  ├─────────────────────────────────────────────────────────>│
 │                  │                     │                 │     fit+eval     │
 │                  │                     │                 │    (3-fold CV)   │
 │                  │<──────────────────────────────────────────────────────────┤
 │                  │                     │                 │         best_model│
 │                  │                     │                 │                 │
 │                  │ gridSearch(SVM)     │                 │                 │
 │                  ├─────────────────────────────────────────────────────────>│
 │                  │                     │                 │  with StandardScaler
 │                  │<──────────────────────────────────────────────────────────┤
 │                  │                     │                 │                 │
 │                  │ train(KNN)          │                 │                 │
 │                  ├─────────────────────────────────────────────────────────>│
 │                  │                     │                 │  with StandardScaler
 │                  │<──────────────────────────────────────────────────────────┤
 │                  │                     │                 │                 │
 │                  │ save_models()       │                 │                 │
 │                  ├─────────────────────────────────────────────────────────>│
 │                  │                     │                 │  .pkl files     │
 │<─ results ───────┤                     │                 │                 │
```

---

## 3. Activity Diagram - Data Processing Flow

```
                    ┌─────────────────────────┐
                    │   START: Load Raw Data  │
                    └────────────┬────────────┘
                                 │
                ┌────────────────▼────────────────┐
                │  Load ratings.csv (300K)        │
                │  Load movies.csv                │
                │  Load genome_scores.csv         │
                └────────────────┬────────────────┘
                                 │
                ┌────────────────▼────────────────┐
                │  Merge ratings with movies      │
                │  (on movieId)                   │
                └────────────────┬────────────────┘
                                 │
                ┌────────────────▼────────────────┐
                │  Parse genre strings into lists │
                │  "Action|Comedy" → list         │
                └────────────────┬────────────────┘
                                 │
                ┌────────────────▼────────────────┐
                │  Merge with genome scores       │
                │  Calculate avg_tag_score        │
                └────────────────┬────────────────┘
                                 │
                ┌────────────────▼────────────────┐
                │  Calculate movie popularity     │
                │  (count per movieId)            │
                └────────────────┬────────────────┘
                                 │
                ┌────────────────▼────────────────┐
                │ FOR EACH USER:                  │
                │ ├─ Skip if <5 ratings          │
                │ ├─ Calculate 20 genre avgs     │
                │ ├─ Calculate 20 genre props    │
                │ ├─ Calculate user statistics   │
                │ └─ Determine target (most      │
                │    watched genre)              │
                └────────────────┬────────────────┘
                                 │
                ┌────────────────▼────────────────┐
                │  Features: X(2069, 44)          │
                │  Labels: y(2069,)               │
                └────────────────┬────────────────┘
                                 │
                ┌────────────────▼────────────────┐
                │  Filter classes with <2 samples │
                │  Remove 2 rare classes          │
                │  Result: 12 classes remaining  │
                └────────────────┬────────────────┘
                                 │
                ┌────────────────▼────────────────┐
                │  Train/Test Split (80/20)       │
                │  With stratification            │
                │  X_train: (1656, 44)            │
                │  X_test:  (413, 44)             │
                └────────────────┬────────────────┘
                                 │
                        ┌────────┴────────┐
                        │                 │
                ┌───────▼────────┐ ┌─────▼────────┐
                │  XGBoost       │ │  SVM + Ridge │
                │  GridSearch CV │ │  GridSearch  │
                │  3-fold        │ │  5-fold      │
                └───────┬────────┘ └─────┬────────┘
                        │                 │
                        │        ┌────────┴────────┐
                        │        │                 │
                ┌───────▼────────▼───┐    ┌────────▼────────┐
                │ KNN (No GridSearch)│    │ Save all models │
                │ Fixed params       │    │ to .pkl files   │
                └───────┬────────────┘    └────────┬────────┘
                        │                          │
                        └──────────────┬───────────┘
                                       │
                        ┌──────────────▼──────────────┐
                        │  COMPLETE: Models Trained   │
                        │  Accuracy Results:          │
                        │  ├─ XGBoost: 94.20% ⭐     │
                        │  ├─ SVM: 93.00%            │
                        │  └─ KNN: 68.60%            │
                        └─────────────────────────────┘
```

---

## 4. Component Diagram - System Architecture

```
┌───────────────────────────────────────────────────────────────────────────┐
│                        CLASSIFICATION SYSTEM                              │
└───────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                           DATA LAYER                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                 │
│  │ ratings.csv  │  │ movies.csv   │  │genome_scores │                 │
│  │  (25M rows)  │  │ (60K movies) │  │ (15M rows)   │                 │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘                 │
│         └──────────────────┬─────────────────┘                         │
│                            │                                           │
│                      ┌─────▼────────┐                                  │
│                      │ DataLoader   │                                  │
│                      └─────┬────────┘                                  │
└────────────────────────────┼─────────────────────────────────────────────┘

┌────────────────────────────┼──────────────────────────────────────────────┐
│                  PREPROCESSING LAYER                                      │
├────────────────────────────┼──────────────────────────────────────────────┤
│                            │                                              │
│          ┌─────────────────▼────────────────┐                             │
│          │ Data Preparation & Merging       │                             │
│          ├─────────────────────────────────┤                             │
│          │ • Merge ratings + movies        │                             │
│          │ • Parse genres                  │                             │
│          │ • Aggregate genome scores       │                             │
│          │ • Calculate popularity          │                             │
│          └─────────────────┬────────────────┘                             │
│                            │                                              │
│          ┌─────────────────▼────────────────┐                             │
│          │ Feature Engineering             │                             │
│          ├─────────────────────────────────┤                             │
│          │ • 20 genre averages             │                             │
│          │ • 20 genre proportions          │                             │
│          │ • 4 user statistics             │                             │
│          │ Output: X(2069, 44)             │                             │
│          └─────────────────┬────────────────┘                             │
│                            │                                              │
│          ┌─────────────────▼────────────────┐                             │
│          │ Target Extraction & Filtering   │                             │
│          ├─────────────────────────────────┤                             │
│          │ • Most-watched genre label      │                             │
│          │ • LabelEncoding                 │                             │
│          │ • Remove rare classes (<2)      │                             │
│          │ Output: y(2069,)                │                             │
│          └─────────────────┬────────────────┘                             │
│                            │                                              │
│          ┌─────────────────▼────────────────┐                             │
│          │ Train/Test Split                │                             │
│          ├─────────────────────────────────┤                             │
│          │ • 80/20 split                   │                             │
│          │ • Stratification: yes            │                             │
│          │ • Random state: 42              │                             │
│          └─────────────────┬────────────────┘                             │
└────────────────────────────┼──────────────────────────────────────────────┘

┌────────────────────────────┼──────────────────────────────────────────────┐
│              MODEL TRAINING LAYER (Parallel)                              │
├────────────────────────────┼──────────────────────────────────────────────┤
│                            │                                              │
│        ┌──────────────────┴──────────────────┐                            │
│        │                                     │                            │
│        ▼                                     ▼                            │
│  ┌──────────────────┐              ┌──────────────────┐                  │
│  │  XGBoost Train   │              │  SVM Train       │                  │
│  ├──────────────────┤              ├──────────────────┤                  │
│  │ GridSearchCV     │              │ GridSearchCV     │                  │
│  │ 3-fold CV        │              │ 5-fold CV        │                  │
│  │ Accuracy: 94.2%  │              │ Accuracy: 93.0%  │                  │
│  └────────┬─────────┘              │ StandardScaler   │                  │
│           │                        └────────┬─────────┘                  │
│           │                                 │                            │
│           │              ┌──────────────────┴────────────────┐            │
│           │              │                                   │            │
│           │              ▼                                   ▼            │
│           │        ┌──────────────────┐        ┌──────────────────┐     │
│           │        │  KNN Train       │        │  Model Selection │     │
│           │        ├──────────────────┤        ├──────────────────┤     │
│           │        │ Fixed params     │        │ Best: XGBoost    │     │
│           │        │ Accuracy: 68.6%  │        │ 94.20% accuracy  │     │
│           │        │ StandardScaler   │        └──────────┬───────┘     │
│           │        └────────┬─────────┘                   │              │
│           └────────────────┬┘                             │              │
│                            │                             │              │
└────────────────────────────┼─────────────────────────────┼──────────────┘

┌────────────────────────────┼─────────────────────────────┼──────────────┐
│              MODEL PERSISTENCE LAYER                                     │
├────────────────────────────┼─────────────────────────────┼──────────────┤
│                            │                             │              │
│          ┌─────────────────▼───────────────────────────┐ │              │
│          │  Save Models to Disk                        │ │              │
│          ├──────────────────────────────────────────────┤ │              │
│          │  • xgboost_best.pkl                         │ │              │
│          │  • svm_best.pkl (+ StandardScaler)         │ │              │
│          │  • knn_best.pkl (+ StandardScaler)         │ │              │
│          └──────────────────────────────────────────────┘ │              │
│                                                            │              │
│                          ┌────────────────────────────────┘              │
│                          │                                              │
│          ┌───────────────▼───────────────┐                              │
│          │  Model Registry & Config      │                              │
│          ├───────────────────────────────┤                              │
│          │  • models_dir/                │                              │
│          │  • config.py settings         │                              │
│          │  • hyperparameters.json       │                              │
│          └───────────────────────────────┘                              │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                         API LAYER                                       │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌───────────────────────────────────────────────────────────┐         │
│  │  POST /analyze-user                                       │         │
│  │  ├─ Input: user_id, model                                │         │
│  │  ├─ Load Models (XGBoost, SVM, KNN)                       │         │
│  │  ├─ Calculate 44 features for user                        │         │
│  │  ├─ Predict top genres with confidence                   │         │
│  │  └─ Output: top_genres, user_stats                        │         │
│  └───────────────────────────────────────────────────────────┘         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 5. State Machine Diagram - Model Lifecycle

```
┌──────────────────────────────────────────────────────────────────────────┐
│                      MODEL STATE MACHINE                                 │
└──────────────────────────────────────────────────────────────────────────┘

              ┌─────────────────┐
              │  INITIALIZED    │
              │  (Empty)        │
              └────────┬────────┘
                       │
              trigger: load_data()
                       │
                       ▼
              ┌─────────────────┐
              │  DATA_LOADED    │
              │  (Raw CSV)      │
              └────────┬────────┘
                       │
         trigger: extract_features()
                       │
                       ▼
              ┌─────────────────┐
              │  FEATURES_READY │
              │  (X: 2069×44)   │
              └────────┬────────┘
                       │
           trigger: train_test_split()
                       │
                       ▼
              ┌─────────────────┐
              │  SPLIT_COMPLETE │
              │  (Train+Test)   │
              └────────┬────────┘
                       │
         trigger: gridsearch_fit() [XGBoost, SVM] OR fit() [KNN]
                       │
                       ▼
              ┌─────────────────┐
              │  MODEL_TRAINED  │
              │  (Fitted)       │
              └────────┬────────┘
                       │
             trigger: evaluate()
                       │
                       ▼
              ┌─────────────────┐
              │  EVALUATED      │
              │  (Accuracy OK)  │
              └────────┬────────┘
                       │
              trigger: save()
                       │
                       ▼
              ┌─────────────────┐
              │  PERSISTED      │
              │  (.pkl file)    │
              └────────┬────────┘
                       │
            trigger: load() [from disk]
                       │
                       ▼
              ┌─────────────────┐
              │  LOADED_READY   │
              │  (In Memory)    │
              └────────┬────────┘
                       │
              trigger: predict()
                       │
                       ▼
              ┌─────────────────┐
              │  PREDICTING     │
              │  (Active)       │
              └─────────────────┘
```

---

## 6. Deployment Diagram - System Infrastructure

```
┌──────────────────────────────────────────────────────────────────────────┐
│                    CLASSIFICATION DEPLOYMENT                             │
└──────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────────┐
│                          CLIENT LAYER                                    │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐       │
│  │  Frontend.html   │  │  Mobile App      │  │  Third-party API │       │
│  │  (Web UI)        │  │  Client          │  │  Consumers       │       │
│  └────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘       │
│           │                     │                     │                 │
│           └─────────────────────┼─────────────────────┘                 │
│                                 │ HTTP/HTTPS                            │
│                                 ▼                                        │
└──────────────────────────────────┼─────────────────────────────────────────┘

┌──────────────────────────────────┼──────────────────────────────────────┐
│                    API SERVER LAYER                                     │
├──────────────────────────────────┼──────────────────────────────────────┤
│                                  │                                      │
│                 ┌────────────────▼──────────────┐                       │
│                 │  FastAPI Server               │                       │
│                 │  (localhost:8888)             │                       │
│                 ├───────────────────────────────┤                       │
│                 │ POST /analyze-user            │                       │
│                 │ ├─ Route Handler              │                       │
│                 │ ├─ Request Validation         │                       │
│                 │ └─ Response Formatting        │                       │
│                 └────────────────┬──────────────┘                       │
│                                  │                                      │
└──────────────────────────────────┼──────────────────────────────────────┘

┌──────────────────────────────────┼──────────────────────────────────────┐
│                   MODEL LAYER                                           │
├──────────────────────────────────┼──────────────────────────────────────┤
│                                  │                                      │
│  ┌────────────────────────────────▼──────────────┐                      │
│  │  Model Management                             │                      │
│  ├─────────────────────────────────────────────┤                      │
│  │  ┌──────────────┐ ┌──────────┐ ┌──────────┐│                      │
│  │  │ XGBoost      │ │ SVM      │ │ KNN      ││                      │
│  │  │ model.pkl    │ │ model    │ │ model    ││                      │
│  │  │ (in memory)  │ │ (loaded) │ │ (loaded) ││                      │
│  │  └──────────────┘ └──────────┘ └──────────┘│                      │
│  │                                             │                      │
│  │  Feature Calculator                         │                      │
│  │  ├─ Load user data                          │                      │
│  │  ├─ Calculate 44 features                   │                      │
│  │  └─ Prepare input array                     │                      │
│  └────────────────────────────────────────────┘                      │
│                                  │                                      │
└──────────────────────────────────┼──────────────────────────────────────┘

┌──────────────────────────────────┼──────────────────────────────────────┐
│                   DATA LAYER                                            │
├──────────────────────────────────┼──────────────────────────────────────┤
│                                  │                                      │
│  ┌────────────────────────────────▼──────────────┐                      │
│  │  Data Sources                                 │                      │
│  ├─────────────────────────────────────────────┤                      │
│  │  ┌─────────────┐ ┌─────────────┐            │                      │
│  │  │ CSV Files   │ │ Cache Layer │            │                      │
│  │  │ ├─ ratings  │ │ (Lazy load) │            │                      │
│  │  │ ├─ movies   │ └─────────────┘            │                      │
│  │  │ └─ genome   │                            │                      │
│  │  └─────────────┘                            │                      │
│  └─────────────────────────────────────────────┘                      │
│                                                                         │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 7. Use Case Diagram - User Interactions

```
                              ┌─────────────────────┐
                              │   Classification    │
                              │      System         │
                              └─────────────────────┘

                        ┌──────────────────────────────┐
                        │                              │
                        ▼                              ▼

            ┌────────────────────────┐   ┌────────────────────────┐
            │   Analyze User         │   │   Train Model          │
            │   (Runtime)            │   │   (Development)        │
            └────────┬───────────────┘   └────────┬───────────────┘
                     │                            │
            ┌────────┴────────┐         ┌─────────┴─────────┐
            │                 │         │                   │
            ▼                 ▼         ▼                   ▼
     ┌─────────────┐   ┌──────────┐ ┌──────────┐   ┌──────────┐
     │ Input User  │   │ Predict  │ │ Load CSV │   │ Fit XG   │
     │ ID          │   │ Genres   │ │ Data     │   │ SVM KNN  │
     └─────────────┘   └──────────┘ └──────────┘   └──────────┘
            │                 │         │                   │
            └─────────────────┼─────────┴───────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │  Return Results  │
                    │  (Genres +       │
                    │   Confidence)    │
                    └──────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │  Display to User │
                    │  (Frontend/API)  │
                    └──────────────────┘
```

---

## PlantUML Source Code

You can use these PlantUML diagrams with tools like:
- PlantUML.com (online editor)
- VS Code Extension: PlantUML
- Draw.io with PlantUML

```plantuml
@startuml Classification_Pipeline

class DataLoader {
    - ratings: DataFrame
    - movies: DataFrame
    - genome_scores: DataFrame
    + load_ratings()
    + load_movies()
    + load_genome()
}

class UserFeatures {
    - genre_avg: float[20]
    - genre_prop: float[20]
    - user_avg: float
    - user_count: float
    + calculate_features()
    + get_target_genre()
}

class TrainingData {
    - X_train: array
    - X_test: array
    - y_train: array
    - y_test: array
    + train_test_split()
    + get_metrics()
}

class XGBoostModel {
    - accuracy: float = 94.20%
    + fit()
    + predict()
    + save()
}

class SVMModel {
    - accuracy: float = 93.00%
    - scaler: StandardScaler
    + fit()
    + predict()
}

class KNNModel {
    - accuracy: float = 68.60%
    - scaler: StandardScaler
    + fit()
    + predict()
}

DataLoader --> UserFeatures : generates
UserFeatures --> TrainingData : creates
TrainingData --> XGBoostModel : trains
TrainingData --> SVMModel : trains
TrainingData --> KNNModel : trains

@enduml
```

These diagrams provide:
1. **Class relationships** - Data structures and models
2. **Sequential flow** - Step-by-step process
3. **Activity flow** - Decision points and loops
4. **System components** - How parts integrate
5. **State transitions** - Model lifecycle
6. **Deployment** - Infrastructure layout
7. **Use cases** - User interactions

All diagrams are in ASCII format for markdown and include PlantUML source! 🎨
