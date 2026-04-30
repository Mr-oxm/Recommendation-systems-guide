# Types of Recommendation Systems — Deep Dive

## The Recommendation Problem

Given a set of **users** U, a set of **items** I, and some **interaction data** D:
> Find a function f(u, i) → relevance score that predicts how much user u will like item i.

---

## Taxonomy

```
RECOMMENDATION SYSTEMS
│
├── COLLABORATIVE FILTERING (CF)
│   ├── Memory-Based
│   │   ├── User-User CF   → find similar users
│   │   └── Item-Item CF   → find similar items
│   └── Model-Based
│       ├── Matrix Factorization  (SVD, ALS, NMF)
│       └── Deep Learning         (NCF, Two-Tower, BERT4Rec)
│
├── CONTENT-BASED FILTERING (CB)
│   ├── TF-IDF + Cosine Similarity
│   ├── Word2Vec / Item2Vec embeddings
│   └── Feature-based (structured item metadata)
│
├── HYBRID
│   ├── Weighted (linear combination)
│   ├── Switching (pick model by condition)
│   ├── Cascade (cheap filter → expensive re-rank)
│   ├── Feature augmentation (output of A as input to B)
│   └── Mixed (show different model results in same UI)
│
├── KNOWLEDGE-BASED
│   └── Rule-based, constraint propagation (financial advisors, etc.)
│
└── CONTEXT-AWARE
    ├── Session-Based         → uses current session
    ├── Time-of-day / Location
    └── Sequential (GRU4Rec, BERT4Rec)
```

---

## Collaborative Filtering

**Assumption:** Users who agreed in the past will agree in the future.

### Explicit vs Implicit Feedback

| | Explicit | Implicit |
|--|---------|---------|
| **Data** | Star ratings, thumbs up/down | Clicks, views, purchases, time spent |
| **Signal** | Clear preference signal | Ambiguous (no interaction ≠ dislike) |
| **Sparsity** | Very sparse (people rate few items) | Dense |
| **Examples** | Netflix ratings, Amazon reviews | Spotify plays, YouTube watches |

### Cold Start Problem
- **New user:** No interaction history → CF can't help
- **New item:** No interactions from users → CF can't model it
- Solution: Hybrid with content-based + ask onboarding questions

---

## Content-Based Filtering

**Assumption:** Users like items similar to what they've liked before.

**No community data needed** — only item features.

```
item_profile(movie) = {
  genre: "Action",
  tags:  ["blockbuster", "sequel"],
  year:  2023,
  director: "James Cameron"
}

user_profile = weighted average of profiles of liked items

score(user, item) = cosine_similarity(user_profile, item_profile)
```

### Pros
- Works for new items (no interactions needed)
- Transparent / explainable ("Because you liked X…")
- No need for other users' data

### Cons
- Over-specialisation problem: never surprises the user
- Requires rich item metadata
- Can't capture community taste

---

## Hybrid Systems

Netflix uses **200+ models** and combines their outputs.

### Cascade (most common in industry)
```
Stage 1 — RETRIEVAL (Candidate Generation)
   Two-Tower model: from 10M items → top 1000 candidates
   (fast, approximate)

Stage 2 — RANKING (Scoring)
   Gradient Boosted Trees or Deep Ranker
   from 1000 → top 50
   (slower, uses rich features)

Stage 3 — RE-RANKING / BUSINESS RULES
   Apply diversity, freshness, business constraints
   from 50 → top 10 shown to user
```

---

## When to use which?

| Situation | Best approach |
|-----------|--------------|
| New platform, few users/items | Popularity-based baseline |
| Rich item descriptions + new items | Content-based (TF-IDF, embeddings) |
| Established platform, many users | Collaborative Filtering (ALS, SVD) |
| Anonymous / session users | Session-based (co-occurrence, GRU4Rec) |
| Scale to millions | Two-Tower + ANN retrieval |
| Need explainability | Item-Item CF or Knowledge-Based |
| Business constraints matter | Cascade + re-ranking rules |

---

## Industry Examples

| Company | Primary Approach | Scale |
|---------|-----------------|-------|
| **Netflix** | Two-Tower + contextual bandits + A/B testing | 200M users |
| **Spotify** | Collaborative embeddings + content similarity | 600M users |
| **Amazon** | Item-Item CF (patent) + ML ranking | 350M+ items |
| **YouTube** | Two separate neural networks (retrieve + rank) | 2B+ videos |
| **LinkedIn** | Graph Neural Networks + member signals | 900M members |
| **Airbnb** | Embedding-based + real-time signals | 7M listings |
| **TikTok** | Multi-objective ranking (likes, shares, completion rate) | 1B+ users |
