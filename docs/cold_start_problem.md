# Cold Start Problem — Complete Guide

## What is Cold Start?

Cold start refers to the difficulty of making recommendations when there is **insufficient historical data**.

Three variants:

| Type | Problem | Who is affected |
|------|---------|-----------------|
| **New User** | No interaction history | First-time and anonymous users |
| **New Item** | No ratings/interactions | Newly added products, articles, songs |
| **New System** | No users, no interactions | Platform launch phase |

---

## The Cold Start Matrix

```
                        USER DATA
                    Sparse      Dense
        ┌───────────┬──────────────────────────┐
        │  Sparse   │ 🔴 Worst case             │
ITEM    │           │ → Popularity + onboarding │
DATA    ├───────────┼──────────────────────────┤
        │  Dense    │ 🟡 Content-based helps    │
        │           │ → CB for items, pop for u │
        └───────────┴──────────────────────────┘
```

---

## Solutions by Cold Start Type

### 1. New User Cold Start

#### A. Onboarding / Taste Collection
Ask the user explicitly: "Pick 5 genres you like", rate a few popular items.

```python
# Pseudo-code
def onboard_new_user(user_id):
    popular_items = get_top_popular_items(n=20)
    ratings = ask_user_to_rate(popular_items)
    warm_start_user_profile(user_id, ratings)
```

#### B. Demographic-based inference
Use age, location, device → segment user → assign segment-average preferences.

#### C. Popularity fallback
Show globally or contextually popular items (country, time-of-day).

#### D. Contextual bandits (industry standard)
Treat new users as *exploration problem*:
- Explore: try varied recommendations to learn preferences
- Exploit: as signal accumulates, shift to CF/DL models
- Algorithm: LinUCB, Thompson Sampling

---

### 2. New Item Cold Start

#### A. Content-Based Bootstrapping
Use item metadata to find k nearest existing items. Seed the new item with their interaction patterns.

```python
def bootstrap_new_item(new_item_features, existing_items):
    similar_items = content_model.find_similar(new_item_features, k=10)
    # Recommend new item to users who liked similar items
    candidates = get_users_who_liked(similar_items)
    push_to_candidates(new_item_id, candidates)
```

#### B. Item Feature Embeddings
Train a content tower (e.g., from Two-Tower model) that maps item features → embedding space shared with CF embeddings. New items can be embedded immediately using their features.

#### C. Freshness Boost
Artificially inflate new item scores for a period to gather initial interactions.

```python
score = base_score + freshness_bonus(days_since_added, peak=3, decay=7)
```

---

### 3. Hybrid Approach (Recommended in Practice)

```
User richness score = f(n_ratings, n_interactions, days_active)

if user_richness_score < threshold:
    # Cold user: use content-based + popularity
    recommendations = alpha * content_based_recs
                    + (1-alpha) * popularity_recs
else:
    # Warm user: trust collaborative filtering
    recommendations = cf_recs
```

Dynamically increase CF weight as user accumulates more data.

---

## Evaluation: Isolating Cold Start Performance

Test your model on specifically cold-start users:

```python
# Split by user interaction count BEFORE training
cold_users = ratings[ratings['user_id'].isin(
    ratings.groupby('user_id').filter(lambda x: len(x) <= 5)['user_id']
)]

# Evaluate separately
cold_start_metrics = evaluate(model, cold_users)
warm_metrics       = evaluate(model, warm_users)

# Report both — a model good at warm but bad at cold is still broken
```

---

## Cold Start in Industry

| Company | Solution |
|---------|---------|
| **Spotify** | Music features (tempo, genre, acoustics) for new tracks — no plays needed |
| **Netflix** | Artwork A/B testing for new titles + global popularity by region |
| **Amazon** | Product taxonomy + seller-provided attributes seeds CB similarity |
| **TikTok** | Every video gets shown to a "seed" audience. Signal propagates → CF kicks in |
| **LinkedIn** | Profile completeness → segment-based job/connection recommendations |
