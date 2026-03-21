# Recommendation Pipeline - UML Diagrams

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
│ + load_ratings_sample(n=5000): DataFrame                        │
│ + load_movies(): DataFrame                                      │
│ + load_genome_scores(): DataFrame                               │
│ + merge_data(): DataFrame                                       │
└─────────────────────────────────────────────────────────────────┘
           │
           ↓
┌─────────────────────────────────────────────────────────────────┐
│              HybridRecommenderBuilder                            │
├─────────────────────────────────────────────────────────────────┤
│ + build_user_item_matrix(): DataFrame                           │
│ + extract_movie_stats(): array                                  │
│ + extract_content_features(): array                             │
│ + calculate_trend_score(): array                                │
│ + scale_matrices(): (array, array)                              │
│ + combine_hybrid(): array                                       │
│ + train_knn(): NearestNeighbors                                 │
│ + save_model(path): None                                        │
│                                                                 │
│ Features: 57 total (33 collab + 24 content)                    │
└─────────────────────────────────────────────────────────────────┘
           │
           ↓
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│  ┌────────────────────┐       ┌─────────────────────┐          │
│  │Collaborative Matrix│       │Content Features     │          │
│  ├────────────────────┤       ├─────────────────────┤          │
│  │ Shape: (2411, 33)  │       │ Shape: (2411, 24)   │          │
│  │ Movies × Users     │       │ Movie attributes    │          │
│  │ Values: Ratings    │       │ Stats + Genres +    │          │
│  │ (0-5) or 0         │       │ Trend               │          │
│  │                    │       │                     │          │
│  │ Captures:          │       │ Captures:           │          │
│  │ User behavior      │       │ Movie characteristics│          │
│  │ patterns           │       │ and quality         │          │
│  └────────────────────┘       └─────────────────────┘          │
│           │                           │                         │
│           ↓                           ↓                         │
│  ┌────────────────────┐       ┌─────────────────────┐          │
│  │Scale (StandardS.)  │       │Scale (StandardS.)   │          │
│  │(33 features each)  │       │(24 features each)   │          │
│  └────────────────────┘       └─────────────────────┘          │
│           │                           │                         │
│           └─────────────┬─────────────┘                         │
│                         ↓                                       │
│            ┌────────────────────────┐                          │
│            │Weighted Combination    │                          │
│            │(45% + 55%)             │                          │
│            └────────────────────────┘                          │
│                         │                                       │
│                         ↓                                       │
│            ┌────────────────────────┐                          │
│            │Hybrid Matrix           │                          │
│            │Shape: (2411, 57)       │                          │
│            │Blended features        │                          │
│            └────────────────────────┘                          │
│                         │                                       │
└─────────────────────────────────────────────────────────────────┘
           │
           ↓
┌─────────────────────────────────────────────────────────────────┐
│          NearestNeighbors (KNN)                                 │
├─────────────────────────────────────────────────────────────────┤
│ - n_neighbors: int = 6                                          │
│ - metric: str = 'cosine'                                        │
│ - algorithm: str = 'brute'                                      │
│ - n_jobs: int = -1 (parallel)                                   │
│                                                                 │
│ + fit(hybrid_matrix): self                                      │
│ + kneighbors(query_vector): (distances, indices)                │
│                                                                 │
│ Output: Top 6 neighbors (incl. query) → 5 recommendations       │
└─────────────────────────────────────────────────────────────────┘
           │
           ↓
┌─────────────────────────────────────────────────────────────────┐
│               RecommendationModel                                │
├─────────────────────────────────────────────────────────────────┤
│ - knn: NearestNeighbors                                         │
│ - hybrid_matrix: array (2411, 57)                               │
│ - movie_ids: array (2411,)                                      │
│ - scaler_collab: StandardScaler                                 │
│ - scaler_content: StandardScaler                                │
│ - collab_ratio: float = 0.45                                    │
│ - content_ratio: float = 0.55                                   │
│                                                                 │
│ + predict(user_id, n_recommendations=5): list[dict]             │
│ + get_similar_movies(movie_id, n=5): list[dict]                 │
│ + get_recommendation_with_scores(movie_id): list[(id, score)]   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. Sequence Diagram

```
User/System   DataLoader   HybridBuilder   KNN   Storage
     │             │           │           │        │
     │─ train()───→│           │           │        │
     │             │           │           │        │
     │             │─ load_ratings_sample()        │
     │             │← (5K ratings)                 │
     │             │                               │
     │             │─ load_movies()────────────────│
     │             │← (2411 movies)                │
     │             │                               │
     │             │─ load_genome_scores()         │
     │             │← (tag relevance)              │
     │             │                               │
     │             │─ merge_data()────────────────│
     │             │← (merged 5K ratings)          │
     │             │                               │
     │             │   build_user_item_matrix()───→│
     │             │   (2411 movies, 33 users)     │
     │             │   Values: ratings (0-5)       │
     │             │←                              │
     │             │                               │
     │             │   extract_movie_stats()──────→│
     │             │   (avg_rating, num_ratings,   │
     │             │    avg_tag_score)             │
     │             │←                              │
     │             │                               │
     │             │   calculate_trend_score()────│
     │             │   (recent avg × log count)    │
     │             │←                              │
     │             │                               │
     │             │   create_genre_dummies()─────→│
     │             │   (20 one-hot genres)         │
     │             │←                              │
     │             │                               │
     │             │   build content_features()────│
     │             │   (2411 movies, 24 features)  │
     │             │←                              │
     │             │                               │
     │             │   scale_matrices()────────────│
     │             │   (StandardScaler both)       │
     │             │←  (collab_scaled: 2411×33)    │
     │             │←  (content_scaled: 2411×24)   │
     │             │                               │
     │             │   combine_hybrid()───────────→│
     │             │   (0.45 × collab +            │
     │             │    0.55 × content)            │
     │             │←  (hybrid_matrix: 2411×57)    │
     │             │                               │
     │             │   fit(hybrid_matrix)──────────│
     │             │      KNN learns               │
     │             │      similarity structure     │
     │             │                      │        │
     │             │                      │        │
     │             │                      │←       │
     │             │                               │
     │             │   save_model()────────────────────→ pkl
     │             │   (KNN + matrices + scalers)      │
     │             │                                   │
     │←─ complete──────────────────────────────────────┤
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
                  │ genome_scores.csv   │
                  └─────────────────────┘
                            │
                            ↓
                  ┌─────────────────────┐
                  │ Merge All Data      │
                  │ (ratings + movies + │
                  │  genome_scores)     │
                  └─────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
        ↓                   ↓                   ↓
┌─────────────────┐ ┌──────────────────┐ ┌──────────────┐
│Build User-Item  │ │Extract Movie     │ │Extract Genre │
│Matrix           │ │Statistics        │ │Dummies       │
│(2411×33)        │ │(avg_rating,      │ │(20 genres)   │
│Ratings: 0-5     │ │num_ratings,      │ │              │
└─────────────────┘ │avg_tag_score)    │ └──────────────┘
        │           └──────────────────┘            │
        │                   │                       │
        │           ┌───────┴────────┬──────────────┘
        │           ↓                ↓
        │      ┌────────────────────────────┐
        │      │Calculate Trend Score       │
        │      │(recent_avg × log(count))   │
        │      │Top 15% most recent         │
        │      └────────────────────────────┘
        │                   │
        └─────────┬─────────┴────────────────┐
                  ↓                          ↓
        ┌──────────────────────┐  ┌──────────────────┐
        │Combine Content       │  │StandardScaler    │
        │Features (24 total)   │  │(Collaborative)   │
        │- Stats (3)           │  │                  │
        │- Genres (20)         │  │Collab scaled:    │
        │- Trend (1)           │  │(2411, 33)        │
        └──────────────────────┘  └──────────────────┘
                  │                        │
                  │        ┌───────────────┘
                  │        │
                  ↓        ↓
        ┌──────────────────────────┐
        │StandardScaler (Content)  │
        │Content scaled: (2411, 24)│
        └──────────────────────────┘
                  │
                  ↓
        ┌──────────────────────────┐
        │Weighted Combination      │
        │hybrid = 0.45 × collab +  │
        │         0.55 × content   │
        │Result: (2411, 57)        │
        └──────────────────────────┘
                  │
                  ↓
        ┌──────────────────────────┐
        │Train KNN Model           │
        │n_neighbors=6             │
        │metric='cosine'           │
        │algorithm='brute'         │
        │n_jobs=-1                 │
        └──────────────────────────┘
                  │
                  ↓
        ┌──────────────────────────┐
        │Save Model Package        │
        │- KNN model               │
        │- Hybrid matrix           │
        │- Movie IDs               │
        │- Scalers (collab+content)│
        │- Weights (0.45, 0.55)    │
        └──────────────────────────┘
                  │
                  ↓
                END
```

---

## 4. Component Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                  Recommendation System Architecture                  │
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
│  │       Collaborative Filtering Matrix Builder              │    │
│  ├────────────────────────────────────────────────────────────┤    │
│  │                                                            │    │
│  │  [DataMerging]                                            │    │
│  │       │                                                   │    │
│  │       └──→ [UserItemPivot]                                │    │
│  │            Rows: 2411 movies                              │    │
│  │            Cols: 33 users                                 │    │
│  │            Values: Ratings (0-5)                          │    │
│  │                                                            │    │
│  └────────────────────────────────────────────────────────────┘    │
│                             │                                       │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │      Content-Based Feature Matrix Builder                 │    │
│  ├────────────────────────────────────────────────────────────┤    │
│  │                                                            │    │
│  │  [ExtractMovieStats]    (3 features)                       │    │
│  │  ├─ movie_avg_rating                                       │    │
│  │  ├─ movie_num_ratings                                      │    │
│  │  └─ avg_tag_score                                          │    │
│  │                                                            │    │
│  │  [GenreDummies]         (20 features)                      │    │
│  │  ├─ Action, Comedy, Drama, ...                             │    │
│  │  └─ One-hot encoded                                        │    │
│  │                                                            │    │
│  │  [TrendScore]           (1 feature)                        │    │
│  │  └─ recent_avg × log(recent_count)                         │    │
│  │                                                            │    │
│  │  Result: content_features (2411, 24)                       │    │
│  │                                                            │    │
│  └────────────────────────────────────────────────────────────┘    │
│                             │                                       │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │         Feature Scaling & Hybrid Combination              │    │
│  ├────────────────────────────────────────────────────────────┤    │
│  │                                                            │    │
│  │  [StandardScaler]       [StandardScaler]                   │    │
│  │  (Collaborative)        (Content)                          │    │
│  │  │                       │                                 │    │
│  │  ↓                       ↓                                 │    │
│  │  collab_scaled      content_scaled                         │    │
│  │  (2411, 33)         (2411, 24)                             │    │
│  │   │                  │                                     │    │
│  │   └──────────┬───────┘                                     │    │
│  │              ↓                                             │    │
│  │  ┌──────────────────────────────────┐                     │    │
│  │  │ Weighted Combination             │                     │    │
│  │  │ hybrid = 0.45 × collab +         │                     │    │
│  │  │         0.55 × content           │                     │    │
│  │  │ Result: (2411, 57)               │                     │    │
│  │  └──────────────────────────────────┘                     │    │
│  │                                                            │    │
│  └────────────────────────────────────────────────────────────┘    │
│                             │                                       │
│                             ↓                                       │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │              Model Training Layer                          │    │
│  ├────────────────────────────────────────────────────────────┤    │
│  │                                                            │    │
│  │  [NearestNeighbors]                                        │    │
│  │  ├─ n_neighbors: 6                                         │    │
│  │  ├─ metric: 'cosine'                                       │    │
│  │  ├─ algorithm: 'brute'                                     │    │
│  │  ├─ n_jobs: -1 (parallel)                                  │    │
│  │  └─ Finds 6 nearest movies by cosine similarity            │    │
│  │                                                            │    │
│  └────────────────────────────────────────────────────────────┘    │
│                             │                                       │
│                             ↓                                       │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │        Model Persistence Layer                             │    │
│  ├────────────────────────────────────────────────────────────┤    │
│  │                                                            │    │
│  │  [RecommendationModel]                                     │    │
│  │  ├─ knn: NearestNeighbors (trained)                        │    │
│  │  ├─ hybrid_matrix: array (2411, 57)                        │    │
│  │  ├─ movie_ids: array (2411,)                               │    │
│  │  ├─ scaler_collab: StandardScaler                          │    │
│  │  ├─ scaler_content: StandardScaler                         │    │
│  │  ├─ collab_ratio: 0.45                                     │    │
│  │  └─ content_ratio: 0.55                                    │    │
│  │                                                            │    │
│  └────────────────────────────────────────────────────────────┘    │
│                             │                                       │
│                             ↓                                       │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │      Storage/Cache Layer                                   │    │
│  ├────────────────────────────────────────────────────────────┤    │
│  │  [Models Directory]                                        │    │
│  │  backend/Features/Recommendation/models/                   │    │
│  │  └─ hybrid_recommendation_best.pkl                         │    │
│  │                                                            │    │
│  └────────────────────────────────────────────────────────────┘    │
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
              load_movies() + load_genome_scores()
                                │
                                ↓
                       ┌─────────────────┐
                       │ MERGED_DATA     │
                       │ (all data       │
                       │  combined)      │
                       └─────────────────┘
                                │
              build_user_item_matrix()
              extract_movie_stats()
              calculate_trend_score()
              create_genre_dummies()
                                │
                                ↓
                       ┌─────────────────┐
                       │ FEATURES_       │
                       │ ENGINEERED      │
                       │ (2411×33 collab)│
                       │ (2411×24 content│
                       │  ready)         │
                       └─────────────────┘
                                │
                ┌───────────────┴──────────────┐
                │                              │
        scale_matrices()            scale_matrices()
        (Collaborative)             (Content)
                │                              │
                ↓                              ↓
        ┌──────────────┐          ┌──────────────┐
        │ COLLAB_      │          │ CONTENT_     │
        │ SCALED       │          │ SCALED       │
        │ (2411×33)    │          │ (2411×24)    │
        └──────────────┘          └──────────────┘
                │                              │
                └───────────────┬──────────────┘
                                │
                        combine_hybrid()
                                │
                                ↓
                       ┌─────────────────┐
                       │ HYBRID_READY    │
                       │ (2411×57        │
                       │  combined       │
                       │  matrix ready)  │
                       └─────────────────┘
                                │
                        train_knn()
                                │
                                ↓
                       ┌─────────────────┐
                       │ KNN_TRAINED     │
                       │ (KNN learned    │
                       │  similarity     │
                       │  structure)     │
                       └─────────────────┘
                                │
                        save_model()
                                │
                                ↓
                       ┌─────────────────┐
                       │ PERSISTED       │
                       │ (.pkl file      │
                       │  saved to disk) │
                       └─────────────────┘
                                │
                                ↓
                       ┌─────────────────┐
                       │ LOADED_READY    │
                       │ (model in       │
                       │  memory for     │
                       │  inference)     │
                       └─────────────────┘
                                │
                   user_id provided for recommendation
                                │
                                ↓
                       ┌─────────────────┐
                       │ COMPUTING_      │
                       │ FEATURES        │
                       │ (extracting 57  │
                       │  features for   │
                       │  query movie)   │
                       └─────────────────┘
                                │
                        kneighbors()
                                │
                                ↓
                       ┌─────────────────┐
                       │ FINDING_        │
                       │ NEIGHBORS       │
                       │ (KNN searching  │
                       │  for 6 nearest) │
                       └─────────────────┘
                                │
                       filter_query_movie()
                                │
                                ↓
                       ┌─────────────────┐
                       │ PREDICTED       │
                       │ (5 recommend-   │
                       │  ations returned│
                       │  to user)       │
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
│  │  │ Frontend (recommendation.html)││                              │
│  │  │ - User Input Form            ││                              │
│  │  │ - user_id selector           ││                              │
│  │  │ - Model: Hybrid              ││                              │
│  │  │   (45% Collaborative +       ││                              │
│  │  │    55% Content-Based)        ││                              │
│  │  │ - n_recommendations slider   ││                              │
│  │  │ - Result Display             ││                              │
│  │  │   Movie titles + similarity  ││                              │
│  │  │ - Recommendation explanation ││                              │
│  │  └──────────────────────────────┘│                              │
│  │  │                              │                              │
│  │  │ HTTP POST:                   │                              │
│  │  │ /recommend                   │                              │
│  │  │ {user_id: 1,                 │                              │
│  │  │  n_recommendations: 5}        │                              │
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
│  │  │  /recommend (POST)                              │   │   │
│  │  │    ├─ Extract user_id, n_recommendations        │   │   │
│  │  │    ├─ Load hybrid model                         │   │   │
│  │  │    └─ Call recommend()                          │   │   │
│  │  │                                                 │   │   │
│  │  └─────────────────────────────────────────────────┘   │   │
│  │           │                                             │   │
│  │           ↓                                             │   │
│  │  ┌─────────────────────────────────────────────────┐   │   │
│  │  │ Recommendation Engine                          │   │   │
│  │  ├─────────────────────────────────────────────────┤   │   │
│  │  │                                                 │   │   │
│  │  │  recommend(user_id, n_recommendations=5):       │   │   │
│  │  │    1. Load user ratings from df_ratings        │   │   │
│  │  │    2. Find highest-rated movie (query)         │   │   │
│  │  │    3. Get query_vector from hybrid_matrix      │   │   │
│  │  │    4. Call knn.kneighbors():                   │   │   │
│  │  │       - Query: (1, 57) shape                   │   │   │
│  │  │       - n_neighbors: 6                         │   │   │
│  │  │       - metric: 'cosine'                       │   │   │
│  │  │    5. Get distances and indices                │   │   │
│  │  │    6. Filter out query movie (idx != query)    │   │   │
│  │  │    7. Take top 5 from remaining                │   │   │
│  │  │    8. Map indices to movie_ids                 │   │   │
│  │  │    9. Get movie titles from df_movies          │   │   │
│  │  │    10. Return recommendations with scores      │   │   │
│  │  │                                                 │   │   │
│  │  │  load_models():                                │   │   │
│  │  │    ├─ Load hybrid_recommendation_best.pkl      │   │   │
│  │  │    ├─ Extract knn model                        │   │   │
│  │  │    ├─ Extract hybrid_matrix                    │   │   │
│  │  │    ├─ Extract movie_ids                        │   │   │
│  │  │    ├─ Extract scalers                          │   │   │
│  │  │    └─ Extract weights (0.45, 0.55)             │   │   │
│  │  │                                                 │   │   │
│  │  └─────────────────────────────────────────────────┘   │   │
│  │           │                                             │   │
│  │           ↓                                             │   │
│  │  ┌─────────────────────────────────────────────────┐   │   │
│  │  │ Model Loading Layer                            │   │   │
│  │  ├─────────────────────────────────────────────────┤   │   │
│  │  │  rec_loaded = {                                │   │   │
│  │  │    'hybrid': {                                 │   │   │
│  │  │      'knn': model,                             │   │   │
│  │  │      'hybrid_matrix': array(2411×57),          │   │   │
│  │  │      'movie_ids': array(2411),                 │   │   │
│  │  │      'scaler_collab': scaler,                  │   │   │
│  │  │      'scaler_content': scaler,                 │   │   │
│  │  │      'collab_ratio': 0.45,                     │   │   │
│  │  │      'content_ratio': 0.55                     │   │   │
│  │  │    }                                            │   │   │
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
│  │  Model File:                                            │   │
│  │  └─ hybrid_recommendation_best.pkl                      │   │
│  │     Contains:                                           │   │
│  │     ├─ knn (NearestNeighbors model)                     │   │
│  │     ├─ hybrid_matrix (2411×57)                          │   │
│  │     ├─ movie_ids (2411,)                                │   │
│  │     ├─ scaler_collab (StandardScaler)                   │   │
│  │     ├─ scaler_content (StandardScaler)                  │   │
│  │     ├─ collab_ratio (0.45)                              │   │
│  │     └─ content_ratio (0.55)                             │   │
│  │                                                          │   │
│  │  Path: backend/Features/Recommendation/models/          │   │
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
│  │  ├─ Build user-item collaborative matrix                │   │
│  │  ├─ Extract 24 content features per movie               │   │
│  │  ├─ Scale both matrices separately                      │   │
│  │  ├─ Combine with weights (0.45 + 0.55)                 │   │
│  │  ├─ Train KNN on hybrid matrix                          │   │
│  │  └─ Save complete model package to .pkl                 │   │
│  │                                                          │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 7. Use Case Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                   Recommendation System Use Cases                    │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│                System: Recommendation Engine                         │
│                                                                      │
│  ┌────────────┐                                  ┌──────────────┐  │
│  │   End User │                                  │   ML Engineer│  │
│  │ (Frontend) │                                  │ (Development)│  │
│  └────────────┘                                  └──────────────┘  │
│        │                                                    │      │
│        │ ┌─────────────────────────────────────────┐      │      │
│        ├─┤   Use Case 1: Get Recommendations      ├──────┤      │
│        │ └─────────────────────────────────────────┘      │      │
│        │    Actors: End User                              │      │
│        │    Precondition: Model trained                   │      │
│        │    Main Flow:                                    │      │
│        │    1. User selects user_id                       │      │
│        │    2. User sets n_recommendations (default 5)    │      │
│        │    3. Frontend sends POST to /recommend          │      │
│        │    4. API finds highest-rated movie for user     │      │
│        │    5. API gets 57-dim hybrid vector for movie    │      │
│        │    6. API calls knn.kneighbors(n_neighbors=6)    │      │
│        │    7. API filters out query movie                │      │
│        │    8. API takes top 5 recommendations            │      │
│        │    9. API returns movie titles + scores          │      │
│        │    10. Frontend displays recommendations         │      │
│        │    Alternative Flow:                             │      │
│        │    - Invalid user_id → Show error                │      │
│        │    - User has 0 ratings → Use popularity-based   │      │
│        │    - Cold movie → Skip in recommendations        │      │
│        │    Postcondition: Movies recommended to user     │      │
│        │                                                   │      │
│        │ ┌─────────────────────────────────────────┐      │      │
│        │ │  Use Case 2: Explain Recommendation    │      │      │
│        │ └─────────────────────────────────────────┘      │      │
│        │    Actors: End User                              │      │
│        │    Precondition: Recommendation returned         │      │
│        │    Main Flow:                                    │      │
│        │    1. Click "Why?" on a recommendation           │      │
│        │    2. API calculates similarity score            │      │
│        │    3. API explains: "Because users similar       │      │
│        │       to you rated this 4.5+ stars"              │      │
│        │    4. Show genre match + popularity               │      │
│        │    5. Display reason to user                     │      │
│        │    Postcondition: User understands recommendation│      │
│        │                                                   │      │
│        │ ┌─────────────────────────────────────────┐      │      │
│        │ │  Use Case 3: Rate Recommendation        │      │      │
│        │ └─────────────────────────────────────────┘      │      │
│        │    Actors: End User                              │      │
│        │    Precondition: User watched recommended movie  │      │
│        │    Main Flow:                                    │      │
│        │    1. User provides rating for recommended movie │      │
│        │    2. Frontend saves rating to dataset           │      │
│        │    3. API stores in df_ratings                   │      │
│        │    4. Feedback loop for model improvement        │      │
│        │    Postcondition: Feedback captured              │      │
│        │                                                   │      │
│        │ ┌─────────────────────────────────────────┐      │      │
│        │ │  Use Case 4: Export Recommendations    │      │      │
│        │ └─────────────────────────────────────────┘      │      │
│        │    Actors: End User                              │      │
│        │    Precondition: Recommendations displayed       │      │
│        │    Main Flow:                                    │      │
│        │    1. Click "Export" button                       │      │
│        │    2. Recommendations saved to CSV               │      │
│        │    3. Format: movie_id, title, similarity_score  │      │
│        │    4. File downloaded                            │      │
│        │    Postcondition: User has recommendations file  │      │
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
│        │    Precondition: New/updated rating data available      │
│        │    Main Flow:                                           │
│        │    1. Run python train.py                               │
│        │    2. Load 5K sample of ratings                         │
│        │    3. Build user-item collaborative matrix (2411×33)    │
│        │    4. Extract 24 content features per movie             │
│        │    5. Create 20 genre dummies + stats + trend_score     │
│        │    6. Scale both matrices separately                    │
│        │    7. Combine: hybrid = 0.45×collab + 0.55×content     │
│        │    8. Train KNN(n_neighbors=6, metric='cosine')         │
│        │    9. Save model package to hybrid_recommendation.pkl   │
│        │    Alternative Flow:                                    │
│        │    - Feature count mismatch → Error                     │
│        │    - Training fails → Log error and retry               │
│        │    Postcondition: Model saved, ready for deployment     │
│        │                                                          │
│        │    ┌──────────────────────────────────────┐             │
│        │    │  Use Case 6: Evaluate Recommendations│             │
│        │    └──────────────────────────────────────┘             │
│        │    Actors: ML Engineer                                  │
│        │    Precondition: Model trained                          │
│        │    Main Flow:                                           │
│        │    1. Generate recommendations for test users           │
│        │    2. Calculate coverage (% of movies recommended)       │
│        │    3. Calculate diversity (genre variety)               │
│        │    4. Calculate serendipity (novelty balance)           │
│        │    5. Analyze recommendation quality metrics            │
│        │    6. Compare with baseline/previous model              │
│        │    Postcondition: Quality metrics reported              │
│        │                                                         │
│        │    ┌──────────────────────────────────────┐             │
│        │    │  Use Case 7: Monitor Recommendations │             │
│        │    └──────────────────────────────────────┘             │
│        │    Actors: ML Engineer                                  │
│        │    Precondition: Model in production                    │
│        │    Main Flow:                                           │
│        │    1. Track user feedback on recommendations            │
│        │    2. Monitor recommendation acceptance rate            │
│        │    3. Alert if quality drops below threshold            │
│        │    4. Recommend retraining if needed                    │
│        │    Postcondition: Model performance monitored           │
│        │                                                         │
└──────────────────────────────────────────────────────────────────────┘

Relationships:
  - Get Recommendations (basic use case)
  - Explain Recommendation (extends Get Recommendations)
  - Rate Recommendation (extends Get Recommendations)
  - Export Recommendations (extends Get Recommendations)
  - Train Models (standalone, development task)
  - Evaluate Recommendations (follows Train)
  - Monitor Recommendations (follows deployment)
```

---

## PlantUML Source Code

### Class Diagram (PlantUML)
```plantuml
@startuml Recommendation_Class_Diagram
title Recommendation Pipeline - Class Diagram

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
        + load_ratings_sample(n=5000): DataFrame
        + load_movies(): DataFrame
        + load_genome_scores(): DataFrame
    }

    class HybridRecommenderBuilder {
        + build_user_item_matrix(): DataFrame
        + extract_movie_stats(): array
        + extract_content_features(): array
        + calculate_trend_score(): array
        + scale_matrices(): (array, array)
        + combine_hybrid(): array
        + train_knn(): NearestNeighbors
        + save_model(path): None
    }
}

package "Feature Matrices" {
    class CollaborativeMatrix {
        - shape: (2411, 33)
        - movies: rows
        - users: columns
        - values: ratings (0-5)
    }

    class ContentFeatures {
        - shape: (2411, 24)
        - movie_stats: 3 features
        - genre_dummies: 20 features
        - trend_score: 1 feature
    }

    class HybridMatrix {
        - shape: (2411, 57)
        - collab_weighted: 33 features (45%)
        - content_weighted: 24 features (55%)
        - metric: cosine similarity
    }
}

package "Model Layer" {
    class NearestNeighbors {
        - n_neighbors: int = 6
        - metric: str = 'cosine'
        - algorithm: str = 'brute'
        - n_jobs: int = -1
        + fit(X): self
        + kneighbors(X): (distances, indices)
    }

    class RecommendationModel {
        - knn: NearestNeighbors
        - hybrid_matrix: array
        - movie_ids: array
        - scaler_collab: StandardScaler
        - scaler_content: StandardScaler
        - collab_ratio: float = 0.45
        - content_ratio: float = 0.55
        + predict(user_id, n=5): list[dict]
        + get_similar_movies(movie_id): list[dict]
    }
}

RatingData --> DataLoader
MovieData --> DataLoader
GenomeScore --> DataLoader
DataLoader --> HybridRecommenderBuilder
HybridRecommenderBuilder --> CollaborativeMatrix
HybridRecommenderBuilder --> ContentFeatures
CollaborativeMatrix --> HybridMatrix
ContentFeatures --> HybridMatrix
HybridMatrix --> NearestNeighbors
NearestNeighbors --> RecommendationModel

@enduml
```

---

This documentation provides a complete technical understanding of the Hybrid Recommendation Pipeline with visual representations of its architecture, data flow, algorithms, and operations. The system successfully combines collaborative filtering (user behavior patterns) with content-based filtering (movie attributes) using a weighted approach optimized for movie recommendation tasks.
