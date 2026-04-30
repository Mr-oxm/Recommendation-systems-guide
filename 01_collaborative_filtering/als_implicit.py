"""
als_implicit.py
───────────────
Alternating Least Squares (ALS) for Implicit Feedback

WHEN TO USE
───────────
  You have implicit feedback: clicks, views, purchases, listens —
  not explicit star ratings. The user never said "I dislike this" —
  they just never interacted with it.

THE IMPLICIT FEEDBACK MODEL (Hu, Koren, Volinsky 2008)
───────────────────────────────────────────────────────
  Let rᵤᵢ = raw implicit signal (e.g. play count, click count)

  Convert to binary preference:
    pᵤᵢ = 1 if rᵤᵢ > 0 else 0

  Add confidence weight:
    cᵤᵢ = 1 + α · rᵤᵢ       (α is a hyperparameter, default 40)

  Objective (weighted):
    L = Σᵤᵢ cᵤᵢ(pᵤᵢ - xᵤᵀyᵢ)² + λ(Σᵤ‖xᵤ‖² + Σᵢ‖yᵢ‖²)

ALS TRICK
─────────
  Instead of SGD, fix USERS → solve for ITEMS in closed form,
  then fix ITEMS → solve for USERS. Repeat.

  Closed-form solution (fixing items Y):
    xᵤ = (YᵀCᵤY + λI)⁻¹ · YᵀCᵤpᵤ

  This scales beautifully and parallelises well (used at Netflix/Spotify).
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict

DATA_DIR = Path(__file__).parent.parent / "data"

# ─── action → weight map (industry convention) ────────────────────
ACTION_WEIGHTS: Dict[str, float] = {
    "view":        1.0,
    "click":       2.0,
    "add_to_cart": 4.0,
    "purchase":    8.0,
    "share":       6.0,
}


# ═══════════════════════════════════════════════════════════════════
# DATA LOADING & SIGNAL ENGINEERING
# ═══════════════════════════════════════════════════════════════════

def load_interactions(
    path: Path = DATA_DIR / "interactions.csv",
) -> pd.DataFrame:
    return pd.read_csv(path)


def build_interaction_matrix(
    interactions: pd.DataFrame,
    action_weights: Dict[str, float] = ACTION_WEIGHTS,
) -> pd.DataFrame:
    """
    Aggregate interactions into a user-item implicit signal matrix.
    Each cell = weighted sum of all actions.
    """
    interactions = interactions.copy()
    interactions["weight"] = interactions["action"].map(action_weights).fillna(1.0)

    agg = interactions.groupby(["user_id", "item_id"])["weight"].sum().reset_index()
    matrix = agg.pivot_table(
        index="user_id", columns="item_id", values="weight", fill_value=0
    )
    return matrix


# ═══════════════════════════════════════════════════════════════════
# ALS MODEL
# ═══════════════════════════════════════════════════════════════════

class ALSImplicit:
    """
    ALS for implicit feedback datasets.

    Parameters
    ----------
    n_factors  : Latent factor dimension k
    n_iters    : Number of ALS iterations
    alpha      : Confidence scaling factor (cᵤᵢ = 1 + α·rᵤᵢ)
    reg        : L2 regularisation λ
    """

    def __init__(
        self,
        n_factors: int   = 50,
        n_iters:   int   = 15,
        alpha:     float = 40.0,
        reg:       float = 0.01,
    ):
        self.n_factors = n_factors
        self.n_iters   = n_iters
        self.alpha     = alpha
        self.reg       = reg

        self.X: Optional[np.ndarray] = None   # user factors  (n_users, k)
        self.Y: Optional[np.ndarray] = None   # item factors  (n_items, k)
        self._user_index: list = []
        self._item_index: list = []

    # ── fit ───────────────────────────────────────────────────────

    def fit(self, R_df: pd.DataFrame) -> "ALSImplicit":
        """
        R_df : (n_users × n_items) raw interaction strength matrix.
               Zeros mean no interaction.
        """
        self._user_index = list(R_df.index)
        self._item_index = list(R_df.columns)

        R = R_df.values.astype(float)           # raw signal
        n_users, n_items = R.shape
        k = self.n_factors

        # Confidence matrix  C = 1 + α·R
        C = 1.0 + self.alpha * R

        # Binary preference: P[u,i] = 1 if R[u,i] > 0 else 0
        P = (R > 0).astype(float)

        # Initialise latent factors
        rng   = np.random.default_rng(42)
        self.X = rng.normal(0, 0.01, (n_users, k))
        self.Y = rng.normal(0, 0.01, (n_items, k))
        λI     = self.reg * np.eye(k)

        for it in range(self.n_iters):
            # ── fix Y, solve for X ────────────────────────────────
            YtY = self.Y.T @ self.Y
            for u in range(n_users):
                Cu   = np.diag(C[u])                   # (n_items, n_items)
                A    = self.Y.T @ Cu @ self.Y + λI     # (k, k)
                b    = self.Y.T @ Cu @ P[u]            # (k,)
                self.X[u] = np.linalg.solve(A, b)

            # ── fix X, solve for Y ────────────────────────────────
            XtX = self.X.T @ self.X
            for i in range(n_items):
                Ci   = np.diag(C[:, i])                # (n_users, n_users)
                A    = self.X.T @ Ci @ self.X + λI
                b    = self.X.T @ Ci @ P[:, i]
                self.Y[i] = np.linalg.solve(A, b)

            # Compute approximate training loss
            pred  = self.X @ self.Y.T
            loss  = (C * (P - pred) ** 2).sum()
            print(f"  Iter {it+1:2d}/{self.n_iters}  weighted loss: {loss:,.1f}")

        print("✅ ALS training complete.")
        return self

    # ── recommend ─────────────────────────────────────────────────

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        filter_seen: bool = True,
        seen_items: Optional[set] = None,
    ) -> pd.DataFrame:
        """
        Return top-N item recommendations for user_id.

        Parameters
        ----------
        filter_seen : if True, exclude items with any prior interaction
        seen_items  : set of item_ids to exclude (overrides filter_seen inference)
        """
        if user_id not in self._user_index:
            raise ValueError(f"User {user_id} not in training data.")

        u_idx  = self._user_index.index(user_id)
        scores = self.X[u_idx] @ self.Y.T           # (n_items,)

        df = pd.DataFrame({
            "item_id": self._item_index,
            "score":   scores,
        })

        if seen_items:
            df = df[~df["item_id"].isin(seen_items)]

        return df.sort_values("score", ascending=False).head(n).reset_index(drop=True)

    def similar_items(self, item_id: int, n: int = 10) -> pd.DataFrame:
        """
        Find N most similar items using cosine similarity in latent space.
        """
        if item_id not in self._item_index:
            raise ValueError(f"Item {item_id} not found.")

        i_idx  = self._item_index.index(item_id)
        item_v = self.Y[i_idx]

        norms    = np.linalg.norm(self.Y, axis=1)
        norms[norms == 0] = 1e-10
        sims     = (self.Y @ item_v) / (norms * np.linalg.norm(item_v))

        df = pd.DataFrame({
            "item_id":    self._item_index,
            "similarity": sims,
        })
        return df[df["item_id"] != item_id]\
               .sort_values("similarity", ascending=False)\
               .head(n).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════
# DEMO
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print(" ALS — IMPLICIT FEEDBACK RECOMMENDER DEMO")
    print("=" * 55)

    interactions = load_interactions()
    print(f"\nLoaded {len(interactions):,} interactions | "
          f"{interactions['user_id'].nunique()} users | "
          f"{interactions['item_id'].nunique()} items")
    print("\nAction distribution:")
    print(interactions["action"].value_counts().to_string())

    R_df = build_interaction_matrix(interactions)
    print(f"\nInteraction matrix: {R_df.shape[0]} × {R_df.shape[1]}  "
          f"(sparsity: {1 - R_df.astype(bool).mean().mean():.2%})\n")

    model = ALSImplicit(n_factors=50, n_iters=10, alpha=40, reg=0.01)
    model.fit(R_df)

    test_user = interactions["user_id"].iloc[0]
    seen = set(interactions[interactions["user_id"] == test_user]["item_id"])
    recs = model.recommend(test_user, n=10, seen_items=seen)
    print(f"\nTop-10 for user {test_user} (excluding {len(seen)} seen items):")
    print(recs.to_string(index=False))

    test_item = interactions["item_id"].value_counts().index[0]
    similar   = model.similar_items(test_item, n=5)
    print(f"\nItems similar to item {test_item}:")
    print(similar.to_string(index=False))
