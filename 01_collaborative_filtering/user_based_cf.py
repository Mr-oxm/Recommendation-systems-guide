"""
user_based_cf.py
────────────────
User-Based Collaborative Filtering (Memory-Based CF)

CONCEPT
───────
  "Find users similar to you. Recommend items they liked that you haven't seen."

ALGORITHM STEPS
───────────────
  1. Build user-item rating matrix R  (n_users × n_items)
  2. Compute pairwise user similarity using Pearson or Cosine
  3. For target user u: find K most-similar neighbours
  4. Predict rating for unseen item i:
  
       r̂(u,i) = r̄ᵤ + Σ sim(u,v)·(rᵥᵢ - r̄ᵥ) / Σ |sim(u,v)|
                       v ∈ Nᵢ(u)               v ∈ Nᵢ(u)

     where Nᵢ(u) = K neighbours of u who also rated i
  5. Return top-N items sorted by predicted rating

PROS                    CONS
────────────────────    ──────────────────────────────
• No model training     • Scales poorly (O(n_users²))
• Intuitive             • Cold-start for new users
• Works off-the-shelf   • Sparsity degrades quality
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

# ─── paths ────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent.parent / "data"


# ═══════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════

def load_ratings(path: Path = DATA_DIR / "ratings.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def build_user_item_matrix(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot ratings into a (users × items) matrix.
    Unrated entries are NaN.
    """
    return ratings.pivot_table(
        index="user_id", columns="item_id", values="rating"
    )


# ═══════════════════════════════════════════════════════════════════
# SIMILARITY
# ═══════════════════════════════════════════════════════════════════

def pearson_similarity_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Pearson correlation between all user pairs using only their co-rated items.
    Returns a (n_users × n_users) DataFrame.
    """
    return matrix.T.corr(method="pearson")    # transpose so rows=users


def cosine_similarity_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    """Cosine similarity between users (treating NaN as 0)."""
    M = matrix.fillna(0).values.astype(float)
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    normed = M / norms
    sim = normed @ normed.T
    return pd.DataFrame(sim, index=matrix.index, columns=matrix.index)


# ═══════════════════════════════════════════════════════════════════
# PREDICTION ENGINE
# ═══════════════════════════════════════════════════════════════════

class UserBasedCF:
    """
    User-Based Collaborative Filtering recommender.

    Parameters
    ----------
    k          : Number of nearest neighbours to use
    similarity : 'pearson' or 'cosine'
    min_common : Minimum co-rated items before trusting similarity
    """

    def __init__(
        self,
        k: int = 20,
        similarity: str = "pearson",
        min_common: int = 3,
    ):
        self.k = k
        self.similarity = similarity
        self.min_common = min_common

        self.matrix: Optional[pd.DataFrame] = None
        self.sim_matrix: Optional[pd.DataFrame] = None
        self.user_means: Optional[pd.Series] = None

    # ── fit ───────────────────────────────────────────────────────

    def fit(self, ratings: pd.DataFrame) -> "UserBasedCF":
        """
        Build the user-item matrix and pre-compute similarity matrix.

        Parameters
        ----------
        ratings : DataFrame with columns [user_id, item_id, rating]
        """
        self.matrix = build_user_item_matrix(ratings)
        self.user_means = self.matrix.mean(axis=1)

        if self.similarity == "pearson":
            self.sim_matrix = pearson_similarity_matrix(self.matrix)
        else:
            self.sim_matrix = cosine_similarity_matrix(self.matrix)

        print(f"✅ Fit complete: {self.matrix.shape[0]} users, "
              f"{self.matrix.shape[1]} items, method={self.similarity}")
        return self

    # ── predict rating ────────────────────────────────────────────

    def predict_rating(self, user_id: int, item_id: int) -> float:
        """
        Predict rating user_id would give to item_id.

        Formula:
            r̂(u,i) = r̄ᵤ + Σ sim(u,v)·(rᵥᵢ - r̄ᵥ) / Σ|sim(u,v)|
        """
        if user_id not in self.sim_matrix.index:
            return self.user_means.mean()   # global fallback

        # Get K most similar users who actually rated this item
        user_sims = self.sim_matrix[user_id].drop(user_id)
        item_raters = self.matrix[item_id].dropna()

        neighbours = user_sims[user_sims.index.isin(item_raters.index)]
        neighbours = neighbours.dropna().nlargest(self.k)

        if len(neighbours) == 0:
            return float(self.user_means.get(user_id, self.user_means.mean()))

        num = sum(
            sim * (item_raters[v] - self.user_means[v])
            for v, sim in neighbours.items()
        )
        denom = neighbours.abs().sum()
        if denom == 0:
            return float(self.user_means[user_id])

        user_mean = self.user_means.get(user_id, self.user_means.mean())
        return float(np.clip(user_mean + num / denom, 1.0, 5.0))

    # ── recommend top-N ───────────────────────────────────────────

    def recommend(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """
        Return top-N item recommendations for user_id.

        Parameters
        ----------
        user_id : target user
        n       : number of recommendations

        Returns
        -------
        DataFrame with [item_id, predicted_rating] sorted descending
        """
        if user_id not in self.matrix.index:
            raise ValueError(f"User {user_id} not found in training data.")

        # Items the user hasn't rated yet
        rated_items = self.matrix.loc[user_id].dropna().index
        all_items   = self.matrix.columns
        unseen      = [i for i in all_items if i not in rated_items]

        predictions = [
            (item_id, self.predict_rating(user_id, item_id))
            for item_id in unseen
        ]
        recs = pd.DataFrame(predictions, columns=["item_id", "predicted_rating"])
        return recs.sort_values("predicted_rating", ascending=False).head(n).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════
# DEMO
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print(" USER-BASED COLLABORATIVE FILTERING — DEMO")
    print("=" * 55)

    ratings = load_ratings()
    print(f"\nLoaded {len(ratings):,} ratings | "
          f"{ratings['user_id'].nunique()} users | "
          f"{ratings['item_id'].nunique()} items")

    model = UserBasedCF(k=20, similarity="pearson")
    model.fit(ratings)

    # Recommend for user 1
    test_user = ratings["user_id"].iloc[0]
    recs = model.recommend(user_id=test_user, n=10)

    print(f"\nTop-10 recommendations for user {test_user}:")
    print(recs.to_string(index=False))

    # Spot-check a single prediction
    test_item = ratings["item_id"].iloc[50]
    pred = model.predict_rating(test_user, test_item)
    actual = ratings.query(
        "user_id == @test_user and item_id == @test_item"
    )["rating"]
    actual_str = f"{actual.values[0]}" if len(actual) else "N/A (not rated)"
    print(f"\nActual rating user={test_user} → item={test_item}: {actual_str}")
    print(f"Predicted rating                                   : {pred:.2f}")
