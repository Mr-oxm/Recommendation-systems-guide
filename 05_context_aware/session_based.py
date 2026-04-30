"""
session_based.py
────────────────
Session-Based Recommender using Popularity + Recency Weighting

WHY SESSION-BASED?
──────────────────
  Traditional CF needs persistent user history.
  But many platforms have anonymous or logged-out users.
  
  Session-based RS only uses the CURRENT SESSION's interactions:
    "User clicked A → B → C, what should we show next?"

  This covers:
    • Anonymous / guest users
    • Short-lived intent (e-commerce shopping sessions)
    • Sequential dependencies

APPROACHES (from simple to complex)
─────────────────────────────────────
  1. Popularity baseline (this file) — great first baseline
  2. Association rules (item A → item B co-occurrence)
  3. Markov chains — P(next_item | last_item)
  4. GRU4Rec — RNN on interaction sequences (see deep learning section)
  5. BERT4Rec — Transformer-based self-attention

THIS FILE IMPLEMENTS
─────────────────────
  • Global popularity recommender (baseline)
  • Session co-occurrence recommender:
      "Users who interacted with X also interacted with Y"
  • Recency-weighted session recommender:
      Recent items in session get higher weight
"""

import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from pathlib import Path
from typing import List, Optional, Dict

DATA_DIR = Path(__file__).parent.parent / "data"


# ═══════════════════════════════════════════════════════════════════
# POPULARITY BASELINE
# ═══════════════════════════════════════════════════════════════════

class PopularityRecommender:
    """
    Recommend the globally most popular items.
    Strong baseline — often hard to beat with complex models.

    Parameters
    ----------
    action_weights : weight per action type for signal strength
    decay_days     : apply time-decay? If > 0, recent interactions weighted higher
    """

    def __init__(
        self,
        action_weights: Optional[Dict[str, float]] = None,
        decay_days:     float = 0.0,
    ):
        self.action_weights = action_weights or {
            "purchase": 5.0, "add_to_cart": 3.0,
            "share": 2.5, "click": 1.5, "view": 1.0,
        }
        self.decay_days    = decay_days
        self.popular_items: Optional[pd.DataFrame] = None

    def fit(self, interactions: pd.DataFrame) -> "PopularityRecommender":
        df = interactions.copy()
        df["weight"] = df["action"].map(self.action_weights).fillna(1.0)

        if self.decay_days > 0:
            now = df["timestamp"].max()
            df["days_ago"] = (now - df["timestamp"]) / 86400
            df["weight"] *= np.exp(-df["days_ago"] / self.decay_days)

        self.popular_items = (
            df.groupby("item_id")["weight"]
              .sum()
              .rename("popularity_score")
              .reset_index()
              .sort_values("popularity_score", ascending=False)
        )
        print(f"✅ Popularity model fit on {len(interactions):,} interactions.")
        return self

    def recommend(
        self,
        n: int = 10,
        exclude: Optional[set] = None,
    ) -> pd.DataFrame:
        df = self.popular_items
        if exclude:
            df = df[~df["item_id"].isin(exclude)]
        return df.head(n).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════
# SESSION CO-OCCURRENCE RECOMMENDER
# ═══════════════════════════════════════════════════════════════════

class SessionCooccurrenceRecommender:
    """
    "Users who interacted with X also interacted with Y."

    For each pair (i, j) in the same session: increment count[i][j].
    At recommendation time: given current session items, aggregate
    their co-occurrence neighbours and rank.

    This is a simplified version of item-KNN on session data.
    """

    def __init__(self, min_count: int = 2):
        self.min_count = min_count
        self.cooc: Dict[int, Counter] = defaultdict(Counter)
        self._all_items: set = set()

    def fit(self, interactions: pd.DataFrame) -> "SessionCooccurrenceRecommender":
        """
        Build co-occurrence matrix from sessions.

        Parameters
        ----------
        interactions : DataFrame with [user_id, item_id, session_id, timestamp]
        """
        sessions = interactions.groupby("session_id")["item_id"].apply(list)
        self._all_items = set(interactions["item_id"].unique())

        for items in sessions:
            items = list(set(items))   # unique per session
            for a in items:
                for b in items:
                    if a != b:
                        self.cooc[a][b] += 1

        # Filter rare co-occurrences
        for a in list(self.cooc.keys()):
            filtered = {b: c for b, c in self.cooc[a].items()
                        if c >= self.min_count}
            self.cooc[a] = Counter(filtered)

        print(f"✅ Co-occurrence graph: {len(self.cooc):,} items "
              f"with at least one neighbour.")
        return self

    def recommend(
        self,
        session_items: List[int],
        n:             int  = 10,
        recency_decay: bool = True,
    ) -> pd.DataFrame:
        """
        Given items seen in *current session*, recommend what to show next.

        Parameters
        ----------
        session_items : list ordered by time (most recent last)
        n             : number of recs
        recency_decay : weight earlier session items less
        """
        if not session_items:
            return pd.DataFrame(columns=["item_id", "score"])

        score_acc: Dict[int, float] = defaultdict(float)

        weights = np.linspace(0.5, 1.0, len(session_items)) if recency_decay else \
                  np.ones(len(session_items))

        for item, w in zip(session_items, weights):
            for neighbour, count in self.cooc.get(item, {}).items():
                if neighbour not in session_items:
                    score_acc[neighbour] += w * count

        if not score_acc:
            return pd.DataFrame(columns=["item_id", "score"])

        df = pd.DataFrame(score_acc.items(), columns=["item_id", "score"])
        return df.sort_values("score", ascending=False).head(n).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════
# DEMO
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print(" SESSION-BASED RECOMMENDER — DEMO")
    print("=" * 55)

    interactions = pd.read_csv(DATA_DIR / "interactions.csv")
    print(f"Loaded {len(interactions):,} interactions | "
          f"{interactions['session_id'].nunique():,} sessions")

    # ── Popularity Baseline ────────────────────────────────────────
    print("\n── Popularity Baseline ──")
    pop = PopularityRecommender(decay_days=30)
    pop.fit(interactions)
    top10_global = pop.recommend(n=10)
    print("Top-10 globally popular items:")
    print(top10_global.to_string(index=False))

    # ── Session co-occurrence ───────────────────────────────────────
    print("\n── Session Co-occurrence ──")
    cooc = SessionCooccurrenceRecommender(min_count=2)
    cooc.fit(interactions)

    # Simulate a live session
    sample_session = interactions.groupby("session_id")["item_id"]\
                                 .apply(list)\
                                 .sample(1, random_state=42)\
                                 .values[0][:3]

    print(f"\nCurrent session items: {sample_session}")
    next_recs = cooc.recommend(session_items=sample_session, n=10)
    print("Next recommended items:")
    print(next_recs.to_string(index=False))
