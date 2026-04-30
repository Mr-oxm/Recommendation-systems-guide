# Industry Best Practices for Recommendation Systems

## The Production Recommendation Pipeline

Every large-scale system follows a multi-stage pipeline. Understanding this pattern is crucial.

```
┌─────────────────────────────────────────────────────────────────────┐
│  USER REQUEST                                                         │
└──────────┬──────────────────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────┐
│  STAGE 1: RETRIEVAL      │  Goal: From 10M items → top 1,000
│                          │  Models: Two-Tower, ALS, BM25
│  Latency target: < 50ms  │  Precision: Low but Recall: High
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│  STAGE 2: SCORING        │  Goal: From 1,000 → top 100
│                          │  Models: LightGBM, Deep Ranker (DCN-V2)
│  Latency target: < 100ms │  Rich features: cross-features, context
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│  STAGE 3: RE-RANKING     │  Goal: Apply business logic
│                          │  Rules: diversity, freshness, sponsored
│  Latency target: < 20ms  │  MMR for diversity, pairwise comparisons
└──────────┬───────────────┘
           │
           ▼
           User sees top 10-20 recommendations
```

---

## Feature Engineering Best Practices

### User Features
```python
user_features = {
    # Behavioural
    "n_interactions_7d":       int,     # recency
    "n_interactions_30d":      int,     # engagement
    "avg_session_length":      float,
    "preferred_hour":          int,     # time-of-day pattern
    "genre_distribution":      dict,    # content affinity

    # Demographic (be careful with privacy / fairness)
    "country":                 str,
    "device_type":             str,

    # Sequence
    "last_5_items":            List[int],   # for sequential models
}
```

### Item Features
```python
item_features = {
    "age_days":                int,     # freshness
    "global_ctr":              float,   # click-through rate
    "genre":                   str,
    "popularity_percentile":   float,
    "avg_rating":              float,
}
```

### Interaction Features (cross-features)
These capture user-item joint signals and are critical for ranking:
```python
cross_features = {
    "user_in_item_country":    bool,     # is this item popular in user's country?
    "genre_match_score":       float,    # user's genre pref × item genre
    "recency_weighted_score":  float,
}
```

---

## Online vs Offline Evaluation

**Critical mistake:** Optimising only offline metrics ≠ business impact.

| Metric Type | Examples | Risk |
|-------------|---------|------|
| **Offline ranking** | NDCG, MRR, Recall@K | May not reflect online engagement |
| **Offline rating** | RMSE, MAE | Optimises prediction, not relevance |
| **Online A/B test** | CTR, watch time, revenue | Gold standard, but slow & expensive |

### The Netflix Paradox
Netflix found that models with better RMSE (offline) didn't always produce better user outcomes (online). **→ Always A/B test.**

---

## A/B Testing Recommendations

```
Control (A): Existing model
Treatment (B): New model

Run for: 2+ weeks (avoid novelty effect)
Segment by: user type (new/returning), geography
Metrics:    primary (CTR, revenue), guardrail (session length, churn)
Significance: p < 0.05, minimum detectable effect defined upfront
```

---

## Diversity, Serendipity, and Fairness

### The Filter Bubble Problem
Pure relevance optimisation creates echo chambers:
- Users only see content similar to past behaviour
- Leads to disengagement over time

### Maximal Marginal Relevance (MMR) for diversity
```
Selected list S; remaining candidates C; λ ∈ [0,1]

MMR(i) = λ · relevance(i) - (1-λ) · max_{j∈S} sim(i, j)

Pick item with highest MMR at each step.
→ λ=1: pure relevance, λ=0: pure diversity
```

### Fairness Considerations
- **Provider fairness:** Don't consistently favour popular item-providers
- **Consumer fairness:** Don't discriminate by gender, race in recommendations
- **Exposure fairness:** New creators deserve some discovery probability

---

## Scalability Patterns

### Offline preprocessing pipeline
```
[Raw Logs] → [Feature Store] → [Training] → [Embedding DB]
                                                    ↓
[User Request] → [User Encoder] → [ANN Search] → [Candidates]
```

### Approximate Nearest Neighbour (ANN)
At 10M items, exact search is too slow. Use:
- **Faiss** (Facebook) — GPU-accelerated, production-grade
- **ScaNN** (Google) — state-of-the-art accuracy/speed
- **Annoy** (Spotify) — tree-based, memory-mapped

```python
import faiss

# Build index (offline, once)
index = faiss.IndexFlatIP(embedding_dim)   # Inner Product = cosine (if normalised)
index.add(item_embeddings)

# Query (online, per user request)
user_emb = encode_user(user_id)
scores, item_indices = index.search(user_emb, k=1000)
```

---

## Observational Bias Handling

### Position bias
Users click more on items in top positions regardless of quality.

Correction: Inverse Propensity Scoring (IPS)
```
Corrected Loss = Σ (rᵤᵢ / P(shown at position k)) · (rᵤᵢ - r̂ᵤᵢ)²
```

### Popularity bias
MF and CF over-recommend popular items.

Correction: Inverse popularity weighting during training.

### Exposure bias
Users can only rate items they've been shown → missing not-at-random.

---

## Deployment Checklist

- [ ] Model versioning and rollback capability
- [ ] Feature drift monitoring (is feature distribution changing?)
- [ ] Prediction latency monitored per percentile (p50, p95, p99)
- [ ] Fallback model (popularity) when primary model fails
- [ ] Logging: record what was shown, what was clicked (for future training)
- [ ] Privacy: user data retention policy, deletion propagation
- [ ] A/B test infrastructure before shipping to production
- [ ] Canary release (1% → 10% → 50% → 100%)
