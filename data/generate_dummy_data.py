"""
generate_dummy_data.py
----------------------
Generates all dummy CSV datasets used across the repo.
Run once:  python data/generate_dummy_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
OUT = Path(__file__).parent

# ── 1. USERS ─────────────────────────────────────────────────────────────────
n_users = 500
users = pd.DataFrame({
    "user_id":   range(1, n_users + 1),
    "age":       RNG.integers(18, 65, n_users),
    "gender":    RNG.choice(["M", "F", "NB"], n_users),
    "country":   RNG.choice(["US", "UK", "CA", "AU", "DE", "FR"], n_users),
    "joined_days_ago": RNG.integers(1, 2000, n_users),
})
users.to_csv(OUT / "users.csv", index=False)
print(f"users.csv          → {len(users)} rows")

# ── 2. ITEMS (movies) ────────────────────────────────────────────────────────
genres = ["Action", "Comedy", "Drama", "Horror", "Romance",
          "Sci-Fi", "Thriller", "Documentary", "Animation", "Fantasy"]
n_items = 200
items = pd.DataFrame({
    "item_id":    range(1, n_items + 1),
    "title":      [f"Movie_{i}" for i in range(1, n_items + 1)],
    "genre":      RNG.choice(genres, n_items),
    "year":       RNG.integers(1990, 2024, n_items),
    "avg_rating": np.round(RNG.uniform(1.0, 5.0, n_items), 1),
    "popularity": RNG.integers(10, 10000, n_items),      # number of times rated
})
items.to_csv(OUT / "items.csv", index=False)
print(f"items.csv          → {len(items)} rows")

# ── 3. RATINGS (explicit feedback) ───────────────────────────────────────────
# Each user rates 5–40 random items
rows = []
for uid in users["user_id"]:
    k = RNG.integers(5, 41)
    iids = RNG.choice(items["item_id"], k, replace=False)
    for iid in iids:
        rows.append({
            "user_id":   uid,
            "item_id":   iid,
            "rating":    float(RNG.choice([1, 2, 3, 4, 5],
                                         p=[0.05, 0.10, 0.20, 0.35, 0.30])),
            "timestamp": int(RNG.integers(1_000_000_000, 1_700_000_000)),
        })
ratings = pd.DataFrame(rows)
ratings.to_csv(OUT / "ratings.csv", index=False)
print(f"ratings.csv        → {len(ratings)} rows")

# ── 4. INTERACTIONS (implicit feedback) ──────────────────────────────────────
actions = ["view", "click", "add_to_cart", "purchase", "share"]
weights = [0.45, 0.25, 0.15, 0.10, 0.05]
rows = []
for uid in users["user_id"]:
    k = RNG.integers(10, 80)
    iids = RNG.choice(items["item_id"], k, replace=True)
    for iid in iids:
        rows.append({
            "user_id":   uid,
            "item_id":   iid,
            "action":    RNG.choice(actions, p=weights),
            "timestamp": int(RNG.integers(1_000_000_000, 1_700_000_000)),
            "session_id": f"s{RNG.integers(1, 5000):05d}",
        })
interactions = pd.DataFrame(rows)
interactions.to_csv(OUT / "interactions.csv", index=False)
print(f"interactions.csv   → {len(interactions)} rows")

# ── 5. ITEM FEATURES (for content-based filtering) ───────────────────────────
item_features = items[["item_id", "title", "genre", "year"]].copy()
all_genres = genres
for g in all_genres:
    item_features[f"genre_{g}"] = (item_features["genre"] == g).astype(int)

# Fake TF-IDF-style tags
tags_pool = ["action-packed", "slow-burn", "star-wars", "romantic", "gory",
             "mind-bending", "family-friendly", "oscar-winner", "cult-classic",
             "based-on-book", "sequel", "indie", "blockbuster"]
item_features["tags"] = [
    "|".join(RNG.choice(tags_pool, RNG.integers(2, 6), replace=False))
    for _ in range(n_items)
]
item_features.to_csv(OUT / "item_features.csv", index=False)
print(f"item_features.csv  → {len(item_features)} rows")

print("\n✅  All dummy datasets generated in ./data/")
