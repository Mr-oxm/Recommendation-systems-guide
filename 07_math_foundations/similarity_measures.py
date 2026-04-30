"""
similarity_measures.py
──────────────────────
Pure implementations of every similarity / distance measure used in
recommendation systems, with inline math explanations.

No ML libraries used — just NumPy so the math stays transparent.
"""

import numpy as np
from typing import Union

Vector = Union[np.ndarray, list]


# ═══════════════════════════════════════════════════════════════════
# 1. COSINE SIMILARITY
# ═══════════════════════════════════════════════════════════════════
# Math:
#   cos(θ) = (A · B) / (‖A‖ · ‖B‖)
#
#   • Ranges from -1 (opposite) to 1 (identical direction)
#   • Independent of vector magnitude — great for sparse rating vectors
#   • Most popular in content-based and collaborative filtering
# ═══════════════════════════════════════════════════════════════════

def cosine_similarity(a: Vector, b: Vector) -> float:
    """
    Cosine similarity between two vectors.

    Parameters
    ----------
    a, b : array-like
        Vectors of equal length.

    Returns
    -------
    float in [-1.0, 1.0]

    Example
    -------
    >>> cosine_similarity([1, 0, 1], [1, 1, 0])
    0.5
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# ═══════════════════════════════════════════════════════════════════
# 2. PEARSON CORRELATION
# ═══════════════════════════════════════════════════════════════════
# Math:
#   r(u, v) = Σᵢ (rᵤᵢ - r̄ᵤ)(rᵥᵢ - r̄ᵥ)
#             ────────────────────────────
#             √[Σᵢ(rᵤᵢ - r̄ᵤ)²] · √[Σᵢ(rᵥᵢ - r̄ᵥ)²]
#
#   • Accounts for individual rating bias (mean-centering)
#   • User A always rates 4–5 vs User B always rates 1–2 → still similar
#   • Preferred for explicit ratings (1–5 stars)
# ═══════════════════════════════════════════════════════════════════

def pearson_correlation(a: Vector, b: Vector) -> float:
    """
    Pearson correlation between two rating vectors.
    Only considers positions where BOTH ratings exist (non-zero).

    Returns
    -------
    float in [-1.0, 1.0]
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    # Only co-rated items
    mask = (a != 0) & (b != 0)
    if mask.sum() < 2:
        return 0.0
    a_co, b_co = a[mask], b[mask]
    a_c, b_c = a_co - a_co.mean(), b_co - b_co.mean()
    denom = np.linalg.norm(a_c) * np.linalg.norm(b_c)
    if denom == 0:
        return 0.0
    return float(np.dot(a_c, b_c) / denom)


# ═══════════════════════════════════════════════════════════════════
# 3. JACCARD SIMILARITY
# ═══════════════════════════════════════════════════════════════════
# Math:
#   J(A, B) = |A ∩ B| / |A ∪ B|
#
#   • Set-based — great for implicit feedback (clicked or not)
#   • Ranges from 0 (no overlap) to 1 (identical sets)
#   • Ignores repeated interactions
# ═══════════════════════════════════════════════════════════════════

def jaccard_similarity(set_a: set, set_b: set) -> float:
    """
    Jaccard similarity between two item sets.

    Example
    -------
    >>> jaccard_similarity({1,2,3}, {2,3,4})
    0.5
    """
    if not set_a and not set_b:
        return 1.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union


# ═══════════════════════════════════════════════════════════════════
# 4. EUCLIDEAN DISTANCE → SIMILARITY
# ═══════════════════════════════════════════════════════════════════
# Math:
#   d(A, B) = √Σᵢ (aᵢ - bᵢ)²
#   sim(A, B) = 1 / (1 + d(A, B))   ← converts to [0, 1]
#
#   • Intuitive geometric distance
#   • Sensitive to scale — always normalise features first
#   • Less popular in RS than cosine/Pearson
# ═══════════════════════════════════════════════════════════════════

def euclidean_similarity(a: Vector, b: Vector) -> float:
    """
    Euclidean-distance-based similarity in [0, 1].
    Closer vectors → score closer to 1.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    dist = np.linalg.norm(a - b)
    return 1.0 / (1.0 + dist)


# ═══════════════════════════════════════════════════════════════════
# 5. ADJUSTED COSINE SIMILARITY
# ═══════════════════════════════════════════════════════════════════
# Math (item-based version):
#   adjcos(i, j) = Σᵤ (rᵤᵢ - r̄ᵤ)(rᵤⱼ - r̄ᵤ)
#                  ─────────────────────────────────────────────
#                  √[Σᵤ(rᵤᵢ - r̄ᵤ)²] · √[Σᵤ(rᵤⱼ - r̄ᵤ)²]
#
#   • Subtracts USER mean (not item mean like Pearson)
#   • Standard for item-item collaborative filtering
# ═══════════════════════════════════════════════════════════════════

def adjusted_cosine_similarity(
    item_i_ratings: dict,
    item_j_ratings: dict,
    user_means: dict,
) -> float:
    """
    Adjusted cosine between two items using user-mean-centred ratings.

    Parameters
    ----------
    item_i_ratings : {user_id: rating}
    item_j_ratings : {user_id: rating}
    user_means     : {user_id: mean_rating}

    Returns
    -------
    float in [-1.0, 1.0]
    """
    common_users = set(item_i_ratings) & set(item_j_ratings)
    if len(common_users) < 2:
        return 0.0

    num, denom_i, denom_j = 0.0, 0.0, 0.0
    for u in common_users:
        mean = user_means.get(u, 0)
        ri = item_i_ratings[u] - mean
        rj = item_j_ratings[u] - mean
        num    += ri * rj
        denom_i += ri ** 2
        denom_j += rj ** 2

    denom = np.sqrt(denom_i) * np.sqrt(denom_j)
    return 0.0 if denom == 0 else num / denom


# ═══════════════════════════════════════════════════════════════════
# BATCH SIMILARITY: user–user or item–item matrix
# ═══════════════════════════════════════════════════════════════════

def cosine_similarity_matrix(matrix: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarity for all rows of a matrix.

    Parameters
    ----------
    matrix : (n, m) — n entities, m features

    Returns
    -------
    (n, n) symmetric similarity matrix
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10          # avoid division by zero
    normalised = matrix / norms
    return normalised @ normalised.T


# ═══════════════════════════════════════════════════════════════════
# DEMO
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("SIMILARITY MEASURES DEMO")
    print("=" * 55)

    u1 = [5, 3, 0, 1, 4]   # user 1 ratings (0 = not rated)
    u2 = [4, 0, 4, 1, 5]   # user 2 ratings

    print(f"\nUser vectors:\n  u1 = {u1}\n  u2 = {u2}")

    print(f"\nCosine Similarity    : {cosine_similarity(u1, u2):.4f}")
    print(f"Pearson Correlation  : {pearson_correlation(u1, u2):.4f}")
    print(f"Jaccard Similarity   : {jaccard_similarity({0,2,4},{1,2,3}):.4f}  (item sets)")
    print(f"Euclidean Similarity : {euclidean_similarity(u1, u2):.4f}")

    print("\nBatch cosine similarity matrix (3 users):")
    M = np.array([[1, 1, 0, 1],
                  [1, 0, 1, 1],
                  [0, 1, 1, 0]], dtype=float)
    print(np.round(cosine_similarity_matrix(M), 4))
