"""
weighted_hybrid.py
──────────────────
Hybrid Recommender: Weighted Combination

MOTIVATION
──────────
  No single recommender is best in all situations:
  • Collaborative filtering fails for new users/items (cold start)
  • Content-based is great for new items but ignores community taste
  • Combining gives best-of-both: ResearchGate does this, Netflix does this

TYPES OF HYBRID APPROACHES
───────────────────────────
  1. WEIGHTED   → Final score = Σ wᵢ · scoreᵢ(u, item)    ← this file
  2. SWITCHING  → Use model A when condition met, else model B
  3. CASCADE    → Filter with cheap model, re-rank with expensive model
  4. FEATURE    → Use output of one model as features for another
  5. MIXED      → Show items from multiple recommenders on same page

WEIGHTED FORMULA
────────────────
  score_hybrid(u, i) = w_cf · score_cf(u, i)
                     + w_cb · score_cb(u, i)

  Weights can be:
    • Fixed (tuned on validation data)
    • Dynamic (adjusted per user based on their data richness)

  For new users → increase content-based weight (no CF history to use).
  For users with many ratings → increase CF weight.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional

DATA_DIR = Path(__file__).parent.parent / "data"

# ── Import our existing models ─────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from collaborative_filtering.user_based_cf import UserBasedCF, load_ratings
from content_based.tfidf_recommender       import TFIDFRecommender, load_items


# ═══════════════════════════════════════════════════════════════════
# SCORE NORMALISATION
# ═══════════════════════════════════════════════════════════════════

def min_max_normalise(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """
    Normalise a score column to [0, 1] for fair combination.
    Essential: raw scores from different models are on different scales.
    """
    df = df.copy()
    mn, mx = df[col].min(), df[col].max()
    df[col] = (df[col] - mn) / (mx - mn + 1e-10)
    return df


# ═══════════════════════════════════════════════════════════════════
# WEIGHTED HYBRID
# ═══════════════════════════════════════════════════════════════════

class WeightedHybrid:
    """
    Combines CF and content-based scores with configurable weights.
    Automatically adapts weights based on user data richness.

    Parameters
    ----------
    cf_weight : Base weight for collaborative filtering (0–1)
    cb_weight : Base weight for content-based filtering (0–1)
    adaptive  : If True, increase CB weight for sparse users

    Note: cf_weight + cb_weight should sum to 1.
    """

    def __init__(
        self,
        cf_weight:  float = 0.7,
        cb_weight:  float = 0.3,
        adaptive:   bool  = True,
        min_ratings_for_cf: int = 5,     # below this, flip to mostly CB
    ):
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight
        self.adaptive  = adaptive
        self.min_ratings_for_cf = min_ratings_for_cf

        self.cf_model: Optional[UserBasedCF]      = None
        self.cb_model: Optional[TFIDFRecommender] = None
        self.ratings:  Optional[pd.DataFrame]     = None

    def fit(
        self,
        ratings: pd.DataFrame,
        items:   pd.DataFrame,
    ) -> "WeightedHybrid":
        """
        Fit both sub-models.
        """
        self.ratings = ratings

        print("Fitting Collaborative Filtering model…")
        self.cf_model = UserBasedCF(k=20, similarity="pearson")
        self.cf_model.fit(ratings)

        print("Fitting Content-Based model…")
        self.cb_model = TFIDFRecommender()
        self.cb_model.fit(items)

        print("✅ Hybrid model ready.")
        return self

    def _get_weights(self, user_id: int) -> Dict[str, float]:
        """
        If adaptive=True, adjust weights based on user's rating count.
        Cold users → favour content-based (no CF signal).
        """
        if not self.adaptive:
            return {"cf": self.cf_weight, "cb": self.cb_weight}

        n_rated = len(
            self.ratings[self.ratings["user_id"] == user_id]
        )
        if n_rated < self.min_ratings_for_cf:
            # Flip: trust content more for cold users
            return {"cf": 0.2, "cb": 0.8}
        return {"cf": self.cf_weight, "cb": self.cb_weight}

    def recommend(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """
        Generate hybrid top-N recommendations.

        Strategy:
          1. Get top-50 from each model (pool of candidates)
          2. Normalise scores to [0, 1]
          3. Compute weighted score
          4. Return top-N
        """
        weights = self._get_weights(user_id)
        pool    = 50   # wider candidate pool before re-ranking

        # ── CF scores ───────────────────────────────────────────
        try:
            cf_recs = self.cf_model.recommend(user_id, n=pool)
            cf_recs = cf_recs.rename(columns={"predicted_rating": "score"})
            cf_recs = min_max_normalise(cf_recs, "score")
            cf_recs = cf_recs.rename(columns={"score": "cf_score"})
        except Exception:
            cf_recs = pd.DataFrame(columns=["item_id", "cf_score"])

        # ── CB scores ───────────────────────────────────────────
        try:
            cb_recs = self.cb_model.recommend_for_user(
                user_id, self.ratings, n=pool
            )
            cb_recs = min_max_normalise(cb_recs, "score")
            cb_recs = cb_recs.rename(columns={"score": "cb_score"})
        except Exception:
            cb_recs = pd.DataFrame(columns=["item_id", "cb_score"])

        # ── Merge & combine ────────────────────────────────────
        merged = pd.merge(cf_recs, cb_recs, on="item_id", how="outer")
        merged["cf_score"] = merged["cf_score"].fillna(0.0)
        merged["cb_score"] = merged["cb_score"].fillna(0.0)

        merged["hybrid_score"] = (
            weights["cf"] * merged["cf_score"]
            + weights["cb"] * merged["cb_score"]
        )

        result = merged[["item_id", "hybrid_score", "cf_score", "cb_score"]]\
                 .sort_values("hybrid_score", ascending=False)\
                 .head(n)\
                 .reset_index(drop=True)

        print(f"  Weights for user {user_id}: CF={weights['cf']:.1f}  CB={weights['cb']:.1f}")
        return result


# ═══════════════════════════════════════════════════════════════════
# DEMO
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print(" WEIGHTED HYBRID RECOMMENDER — DEMO")
    print("=" * 55)

    ratings = load_ratings()
    items   = load_items()

    model = WeightedHybrid(cf_weight=0.7, cb_weight=0.3, adaptive=True)
    model.fit(ratings, items)

    # Warm user
    warm_user = ratings["user_id"].value_counts().index[0]
    recs      = model.recommend(warm_user, n=10)
    print(f"\nTop-10 hybrid recs for WARM user {warm_user}:")
    print(recs.to_string(index=False))

    # Cold user (few ratings)
    cold_user = (
        ratings.groupby("user_id")
               .size()
               .sort_values()
               .index[0]
    )
    recs_cold = model.recommend(cold_user, n=10)
    print(f"\nTop-10 hybrid recs for COLD user {cold_user}:")
    print(recs_cold.to_string(index=False))
