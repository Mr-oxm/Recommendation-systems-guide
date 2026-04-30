"""
metrics.py
──────────
All Standard Recommendation System Evaluation Metrics

WHAT TO EVALUATE
────────────────
  Two types of tasks:
  1. RANKING TASK    → Did we surface the right items in the right order?
  2. RATING TASK     → How accurate is our predicted rating?

  Only use rating metrics (RMSE/MAE) if you have explicit feedback.
  Use ranking metrics for everything else, especially implicit.

NOTATION
────────
  K         : size of recommendation list (e.g. 10 or 20)
  rel(k)    : 1 if item at rank k is relevant, else 0
  n_users   : number of users evaluated
"""

import numpy as np
from typing import List, Set


# ═══════════════════════════════════════════════════════════════════
# 1. PRECISION @ K
# ═══════════════════════════════════════════════════════════════════
# Math:
#   Precision@K = |{relevant items} ∩ {top-K items}| / K
#
# — "Of the K items I showed, how many were actually relevant?"
# — Does NOT penalise for missing relevant items outside top-K
# ═══════════════════════════════════════════════════════════════════

def precision_at_k(recommended: List, relevant: Set, k: int) -> float:
    """
    Parameters
    ----------
    recommended : ordered list of recommended item IDs
    relevant    : set of ground-truth relevant item IDs
    k           : cutoff
    """
    top_k = recommended[:k]
    hits  = sum(1 for item in top_k if item in relevant)
    return hits / k if k > 0 else 0.0


# ═══════════════════════════════════════════════════════════════════
# 2. RECALL @ K
# ═══════════════════════════════════════════════════════════════════
# Math:
#   Recall@K = |{relevant} ∩ {top-K}| / |relevant|
#
# — "Of all relevant items, how many did I surface?"
# — Penalises for missing relevant items
# ═══════════════════════════════════════════════════════════════════

def recall_at_k(recommended: List, relevant: Set, k: int) -> float:
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits  = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


# ═══════════════════════════════════════════════════════════════════
# 3. F1 @ K
# ═══════════════════════════════════════════════════════════════════
# Math:
#   F1@K = 2 · P@K · R@K / (P@K + R@K)
#
# — Harmonic mean of precision and recall
# ═══════════════════════════════════════════════════════════════════

def f1_at_k(recommended: List, relevant: Set, k: int) -> float:
    p = precision_at_k(recommended, relevant, k)
    r = recall_at_k(recommended, relevant, k)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


# ═══════════════════════════════════════════════════════════════════
# 4. NDCG @ K  (Normalised Discounted Cumulative Gain)
# ═══════════════════════════════════════════════════════════════════
# Math:
#   DCG@K  = Σₖ relₖ / log₂(k+1)      (k is 1-indexed)
#
#   IDCG@K = DCG of ideal ranking (all relevant items first)
#
#   NDCG@K = DCG@K / IDCG@K   ∈ [0, 1]
#
# — POSITION MATTERS: relevant items should appear early
# — Gold standard metric for ranking quality
# ═══════════════════════════════════════════════════════════════════

def ndcg_at_k(recommended: List, relevant: Set, k: int) -> float:
    """
    Binary relevance version (rel = 1 if in relevant set, else 0).
    """
    def dcg(items, k_):
        return sum(
            (1.0 / np.log2(rank + 2))   # rank is 0-indexed
            for rank, item in enumerate(items[:k_])
            if item in relevant
        )

    actual_dcg = dcg(recommended, k)
    ideal_dcg  = dcg(list(relevant)[:k], k)  # best possible ranking
    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0


# ═══════════════════════════════════════════════════════════════════
# 5. MEAN RECIPROCAL RANK (MRR)
# ═══════════════════════════════════════════════════════════════════
# Math (over all users):
#   MRR = (1/|U|) Σᵤ 1 / rank_of_first_relevant_item_for_u
#
# — Great for queries where the user wants one good answer
# — Used heavily in search and QA evaluation
# ═══════════════════════════════════════════════════════════════════

def reciprocal_rank(recommended: List, relevant: Set) -> float:
    """RR for a single user. MRR = mean of this across all users."""
    for rank, item in enumerate(recommended, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(
    all_recommended: List[List],
    all_relevant:    List[Set],
) -> float:
    n = len(all_recommended)
    return sum(
        reciprocal_rank(rec, rel)
        for rec, rel in zip(all_recommended, all_relevant)
    ) / n if n > 0 else 0.0


# ═══════════════════════════════════════════════════════════════════
# 6. HIT RATE @ K
# ═══════════════════════════════════════════════════════════════════
# Math:
#   HR@K = (1/|U|) Σᵤ 𝟙[|top-K(u) ∩ relevant(u)| > 0]
#
# — Binary: did we hit at least ONE relevant item?
# — Common in e-commerce and streaming evaluation
# ═══════════════════════════════════════════════════════════════════

def hit_rate_at_k(
    all_recommended: List[List],
    all_relevant:    List[Set],
    k: int,
) -> float:
    hits = sum(
        1 for rec, rel in zip(all_recommended, all_relevant)
        if any(item in rel for item in rec[:k])
    )
    return hits / len(all_recommended) if all_recommended else 0.0


# ═══════════════════════════════════════════════════════════════════
# 7. COVERAGE
# ═══════════════════════════════════════════════════════════════════
# Math:
#   Coverage = |⋃ᵤ Recommended(u)| / |Catalogue|
#
# — "What fraction of the catalogue can the model actually recommend?"
# — A model recommending only 100 of 10,000 items has 1% coverage
# — Also known as Catalog Coverage
# ═══════════════════════════════════════════════════════════════════

def coverage(
    all_recommended: List[List],
    catalogue:       Set,
) -> float:
    all_recs  = set(item for recs in all_recommended for item in recs)
    return len(all_recs & catalogue) / len(catalogue) if catalogue else 0.0


# ═══════════════════════════════════════════════════════════════════
# 8. RATING METRICS (Explicit Feedback only)
# ═══════════════════════════════════════════════════════════════════

def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root Mean Squared Error — penalises large errors more."""
    return float(np.sqrt(((actual - predicted) ** 2).mean()))


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Error — easier to interpret than RMSE."""
    return float(np.abs(actual - predicted).mean())


# ═══════════════════════════════════════════════════════════════════
# CONVENIENCE: compute all ranking metrics at once
# ═══════════════════════════════════════════════════════════════════

def compute_all_metrics(
    all_recommended: List[List],
    all_relevant:    List[Set],
    catalogue:       Set,
    k:               int = 10,
) -> dict:
    """
    Compute the full suite of ranking metrics, averaged across users.

    Returns
    -------
    dict of metric_name → value
    """
    n = len(all_recommended)
    assert n == len(all_relevant), "Mismatched users"

    metrics = {
        f"Precision@{k}":  np.mean([precision_at_k(r, rel, k) for r, rel in zip(all_recommended, all_relevant)]),
        f"Recall@{k}":     np.mean([recall_at_k(r, rel, k)    for r, rel in zip(all_recommended, all_relevant)]),
        f"F1@{k}":         np.mean([f1_at_k(r, rel, k)        for r, rel in zip(all_recommended, all_relevant)]),
        f"NDCG@{k}":       np.mean([ndcg_at_k(r, rel, k)      for r, rel in zip(all_recommended, all_relevant)]),
        "MRR":             mean_reciprocal_rank(all_recommended, all_relevant),
        f"HitRate@{k}":    hit_rate_at_k(all_recommended, all_relevant, k),
        "Coverage":        coverage(all_recommended, catalogue),
    }
    return metrics


# ═══════════════════════════════════════════════════════════════════
# DEMO
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print(" EVALUATION METRICS — DEMO")
    print("=" * 55)

    rng = np.random.default_rng(0)
    catalogue_size = 200
    n_users = 50
    K = 10

    catalogue = set(range(1, catalogue_size + 1))

    # Simulate: each user has 5 truly relevant items
    all_relevant    = [set(rng.choice(list(catalogue), 5, replace=False)) for _ in range(n_users)]
    all_recommended = [list(rng.choice(list(catalogue), K, replace=False)) for _ in range(n_users)]

    m = compute_all_metrics(all_recommended, all_relevant, catalogue, k=K)

    print(f"\nMetrics @ K={K}  (random baseline, so expect low scores):\n")
    for name, val in m.items():
        print(f"  {name:<20}: {val:.4f}")

    # Rating metrics demo
    actual    = rng.uniform(1, 5, 1000)
    predicted = actual + rng.normal(0, 0.5, 1000)
    print(f"\nRating predictions (with σ=0.5 noise):")
    print(f"  RMSE: {rmse(actual, predicted):.4f}")
    print(f"  MAE : {mae(actual, predicted):.4f}")
