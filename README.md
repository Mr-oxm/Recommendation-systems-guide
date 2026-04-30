# 🎯 ML Recommendation Systems — Comprehensive Reference

> A complete, developer-friendly reference for building recommendation systems from scratch.  
> Covers theory, math, clean code implementations, evaluation, and industry best practices.

---

## 📂 Repository Structure

```
recommendation-systems/
│
├── data/                          # Dummy datasets (CSV) + generator script
│
├── 01_collaborative_filtering/    # User-based, Item-based CF, SVD, ALS
├── 02_content_based/              # TF-IDF, Cosine similarity recommenders
├── 03_hybrid/                     # Weighted & switching hybrid approaches
├── 04_deep_learning/              # NCF, Two-Tower neural models
├── 05_context_aware/              # Session-based recommenders
├── 06_evaluation/                 # All evaluation metrics + runner
├── 07_math_foundations/           # Pure math helpers + derivations
│
├── docs/                          # Deep-dive markdown documents
│   ├── types_of_recommenders.md
│   ├── cold_start_problem.md
│   ├── scalability.md
│   └── industry_best_practices.md
│
├── requirements.txt
└── README.md                      ← YOU ARE HERE
```

---

## 🗺️ Quick Navigation

| Section | What you'll learn | Key files |
|---|---|---|
| [Collaborative Filtering](./01_collaborative_filtering/README.md) | Similarity-based and matrix factorization | `user_based_cf.py`, `matrix_factorization_svd.py`, `als_implicit.py` |
| [Content-Based](./02_content_based/README.md) | TF-IDF, item features, cosine similarity | `tfidf_recommender.py` |
| [Hybrid](./03_hybrid/README.md) | Combining multiple signals | `weighted_hybrid.py` |
| [Deep Learning](./04_deep_learning/README.md) | Neural CF, Two-Tower | `neural_collaborative_filtering.py`, `two_tower_model.py` |
| [Context-Aware](./05_context_aware/README.md) | Session-based, sequential | `session_based.py` |
| [Evaluation](./06_evaluation/README.md) | Precision, Recall, NDCG, MRR | `metrics.py`, `evaluation_runner.py` |
| [Math Foundations](./07_math_foundations/README.md) | Similarity measures, matrix ops | `similarity_measures.py` |
| [Docs](./docs/) | Cold start, scalability, industry standards | Markdown deep dives |

---

## 🧭 Recommendation System Types — Bird's Eye View

```
                    ┌─────────────────────────────────┐
                    │     RECOMMENDATION SYSTEMS      │
                    └────────────┬────────────────────┘
                                 │
          ┌──────────────────────┼───────────────────────┐
          │                      │                       │
  ┌───────▼────────┐   ┌────────▼───────┐    ┌──────────▼─────────┐
  │ Collaborative  │   │ Content-Based  │    │    Knowledge-Based  │
  │   Filtering    │   │   Filtering    │    │    (rule-driven)    │
  └───────┬────────┘   └────────┬───────┘    └────────────────────┘
          │                     │
  ┌───────┴──────┐       ┌──────┴──────┐
  │ Memory-Based │       │ TF-IDF      │
  │  • User-User │       │ Cosine Sim  │
  │  • Item-Item │       │ Word2Vec    │
  └──────────────┘       └─────────────┘
  ┌───────┴──────┐
  │ Model-Based  │
  │  • SVD / MF  │
  │  • ALS       │
  │  • NCF       │
  │  • Two-Tower │
  └──────────────┘
          │
  ┌───────┴──────────┐
  │  HYBRID METHODS  │
  │  • Weighted      │
  │  • Switching     │
  │  • Cascade       │
  └──────────────────┘
```

---

## 🚀 Getting Started

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dummy data
```bash
python data/generate_dummy_data.py
```

### 3. Run any model
```bash
# Example: User-based Collaborative Filtering
python 01_collaborative_filtering/user_based_cf.py

# Example: TF-IDF Content-based  
python 02_content_based/tfidf_recommender.py

# Example: Neural Collaborative Filtering
python 04_deep_learning/neural_collaborative_filtering.py
```

### 4. Run all tests
```bash
pytest --tb=short -v
```

### 5. Run evaluation suite
```bash
python 06_evaluation/evaluation_runner.py
```

---

## 📊 Data Schema

### `data/ratings.csv` — Explicit feedback
| user_id | item_id | rating | timestamp |
|---------|---------|--------|-----------|
| 1 | 42 | 4.0 | 1680000000 |

### `data/interactions.csv` — Implicit feedback
| user_id | item_id | action | timestamp | session_id |
|---------|---------|--------|-----------|------------|
| 1 | 42 | click | 1680000000 | s00123 |

### `data/users.csv`
| user_id | age | gender | country | joined_days_ago |

### `data/items.csv`
| item_id | title | genre | year | avg_rating | popularity |

### `data/item_features.csv`
| item_id | title | genre | year | genre_Action | … | tags |

---

## 🧮 Key Concepts at a Glance

### Similarity Measures
| Measure | Formula | Best for |
|---------|---------|---------|
| **Cosine** | `cos(θ) = A·B / (‖A‖‖B‖)` | Sparse vectors, content |
| **Pearson** | `r = Σ(xi-x̄)(yi-ȳ) / σxσy` | Rating normalization |
| **Jaccard** | `|A∩B| / |A∪B|` | Implicit sets |
| **Euclidean** | `√Σ(xi-yi)²` | Dense features |

### Matrix Factorization Core Idea
```
R ≈ U · Vᵀ    (ratings ≈ users × items in latent space)

Minimize: Σ(rui - uᵀi · vi)² + λ(‖ui‖² + ‖vi‖²)
```

---

## 📈 Evaluation Metrics Summary

| Metric | Range | What it measures |
|--------|-------|-----------------|
| **Precision@K** | [0,1] | Fraction of top-K that are relevant |
| **Recall@K** | [0,1] | Fraction of relevant items in top-K |
| **NDCG@K** | [0,1] | Ranked quality (position matters) |
| **MRR** | [0,1] | Where is the first relevant item? |
| **Hit Rate@K** | [0,1] | Did any top-K item hit? |
| **Coverage** | [0,1] | % of catalog recommended |
| **RMSE / MAE** | [0,∞) | Rating prediction error |

---

## 🏭 Industry Context

| Company | Approach | Scale |
|---------|----------|-------|
| **Netflix** | Two-Tower + contextual bandits | 200M+ users |
| **Spotify** | Content embeddings + CF hybrid | Billions of plays/day |
| **Amazon** | Item-Item CF (patented) + DL | 350M+ items |
| **YouTube** | Two-Tower candidate generation + ranking | Billions of videos |
| **LinkedIn** | Graph neural networks | 900M+ members |

---

## 📚 Docs Index

- [Types of Recommenders (deep dive)](./docs/types_of_recommenders.md)
- [Cold Start Problem](./docs/cold_start_problem.md)
- [Scalability Strategies](./docs/scalability.md)
- [Industry Best Practices](./docs/industry_best_practices.md)

---

## 🧪 Testing Philosophy

Each algorithm module ships with:
1. **Unit tests** — correctness of similarity/scoring functions  
2. **Integration tests** — end-to-end recommend on dummy data  
3. **Sanity checks** — output shapes, no NaNs, top-K length  

All tests live in `tests/` subdirectories and use `pytest`.

---

*Built as a reference for developers and students. Each model is self-contained — you can read and run any file independently.*
