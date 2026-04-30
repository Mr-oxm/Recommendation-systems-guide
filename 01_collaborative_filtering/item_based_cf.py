"""
item_based_cf.py
────────────────
Item-Based Collaborative Filtering

CONCEPT
───────
  "Find items similar to what you've already liked. Recommend those."
  Amazon's original recommender patent (1998) used this approach.

WHY ITEM-BASED > USER-BASED AT SCALE?
───────────────────────────────────────
  • Items << Users in most systems
  • Item similarity is more stable over time (users are volatile)
  • Similarity matrix can be precomputed offline → fast online serving

ALGORITHM
─────────
  1. Build user-item matrix R
  2. Compute item-item similarity using Adjusted Cosine:

       adjcos(i,j) = Σᵤ (rᵤᵢ - r̄ᵤ)(rᵤⱼ - r̄ᵤ)
                     ───────────────────────────────────────
                     √[Σᵤ(rᵤᵢ-r̄ᵤ)²] · √[Σᵤ(rᵤⱼ-r̄ᵤ)²]

  3. Predict r̂(u, i) using items u already rated:

       r̂(u,i) = Σⱼ∈Rᵤ sim(i,j)·rᵤⱼ / Σⱼ∈Rᵤ |sim(i,j)|

  4. Return top-N unseen items
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

DATA_DIR = Path(__file__).parent.parent / "data"


# ═══════════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════════

def load_ratings(path: Path = DATA_DIR / "ratings.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def build_user_item_matrix(ratings: pd.DataFrame) -> pd.DataFrame:
    return ratings.pivot_table(
        index="user_id", columns="item_id", values="rating"
    )


# ═══════════════════════════════════════════════════════════════════
# ADJUSTED COSINE SIMILARITY — item × item
# ═══════════════════════════════════════════════════════════════════

def adjusted_cosine_item_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Build (n_items × n_items) similarity matrix using adjusted cosine.
    Subtracts per-USER mean to handle rating scale differences.

    Complexity: O(n_items²) — precompute and cache offline.
    """
    user_means = matrix.mean(axis=1)
    centered   = matrix.subtract(user_means, axis=0)  # subtract row means

    # Treat NaN as 0 for vectorised computation
    C = centered.fillna(0).values.astype(float)        # (users, items)

    norms = np.sqrt((C ** 2).sum(axis=0))              # (items,)
    norms[norms == 0] = 1e-10

    # Adjusted cosine = normalised dot product
    norm_C    = C / norms                              # broadcast
    sim_vals  = norm_C.T @ norm_C                      # (items, items)
    np.fill_diagonal(sim_vals, 0.0)                    # no self-similarity

    return pd.DataFrame(sim_vals,
                        index=matrix.columns,
                        columns=matrix.columns)


# ═══════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════

class ItemBasedCF:
    """
    Item-Based Collaborative Filtering with adjusted cosine similarity.

    Parameters
    ----------
    k         : Top-K similar items considered per prediction
    min_sim   : Minimum similarity threshold to count a neighbour
    """

    def __init__(self, k: int = 30, min_sim: float = 0.0):
        self.k       = k
        self.min_sim = min_sim

        self.matrix:     Optional[pd.DataFrame] = None
        self.sim_matrix: Optional[pd.DataFrame] = None

    def fit(self, ratings: pd.DataFrame) -> "ItemBasedCF":
        """
        Build user-item matrix and precompute item-item similarity.
        """
        self.matrix     = build_user_item_matrix(ratings)
        self.sim_matrix = adjusted_cosine_item_matrix(self.matrix)
        print(f"✅ Fit: {self.matrix.shape[0]} users × "
              f"{self.matrix.shape[1]} items")
        return self

    def predict_rating(self, user_id: int, item_id: int) -> float:
        """
        Predict r̂(u, i) using K most-similar rated items.

        Formula:
            r̂(u,i) = Σⱼ sim(i,j)·rᵤⱼ  /  Σⱼ|sim(i,j)|
        """
        if user_id not in self.matrix.index:
            return 3.0   # global fallback
        if item_id not in self.sim_matrix.index:
            return 3.0

        user_ratings = self.matrix.loc[user_id].dropna()
        item_sims    = self.sim_matrix[item_id]

        # Only items this user rated
        common  = item_sims[user_ratings.index].dropna()
        common  = common[common >= self.min_sim]
        # Top-K
        topk    = common.nlargest(self.k)

        if topk.empty:
            return float(user_ratings.mean())

        num   = (topk * user_ratings[topk.index]).sum()
        denom = topk.abs().sum()
        return float(np.clip(num / denom, 1.0, 5.0))

    def recommend(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """
        Return top-N items the user hasn't rated, ranked by predicted rating.
        """
        if user_id not in self.matrix.index:
            raise ValueError(f"User {user_id} not in training data.")

        rated  = self.matrix.loc[user_id].dropna().index
        unseen = [i for i in self.matrix.columns if i not in rated]

        preds  = [(i, self.predict_rating(user_id, i)) for i in unseen]
        df     = pd.DataFrame(preds, columns=["item_id", "predicted_rating"])
        return df.sort_values("predicted_rating", ascending=False)\
                 .head(n).reset_index(drop=True)

    def most_similar_items(self, item_id: int, n: int = 10) -> pd.Series:
        """
        Return N most-similar items to a given item.
        Useful for 'customers also viewed' widgets.
        """
        return self.sim_matrix[item_id]\
                   .drop(item_id, errors="ignore")\
                   .nlargest(n)


# ═══════════════════════════════════════════════════════════════════
# DEMO
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print(" ITEM-BASED COLLABORATIVE FILTERING — DEMO")
    print("=" * 55)

    ratings = load_ratings()
    model   = ItemBasedCF(k=30)
    model.fit(ratings)

    test_user = ratings["user_id"].iloc[0]
    recs      = model.recommend(user_id=test_user, n=10)
    print(f"\nTop-10 recommendations for user {test_user}:")
    print(recs.to_string(index=False))

    # Similar items example
    test_item = ratings["item_id"].value_counts().index[0]
    similar   = model.most_similar_items(test_item, n=5)
    print(f"\nItems most similar to item {test_item}:")
    print(similar.to_string())
