"""
evaluation_runner.py
─────────────────────
Unified evaluation harness — runs all available models and compares metrics.

Usage:
    python 06_evaluation/evaluation_runner.py
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from collaborative_filtering.user_based_cf    import UserBasedCF
from collaborative_filtering.item_based_cf    import ItemBasedCF
from collaborative_filtering.matrix_factorization_svd import FunkSVD, train_test_split
from content_based.tfidf_recommender          import TFIDFRecommender, load_items
from evaluation.metrics                       import compute_all_metrics, rmse, mae

DATA_DIR = Path(__file__).parent.parent / "data"
K        = 10   # evaluation cutoff


# ───────────────────────────────────────────────────────────────────
# LEAVE-ONE-OUT TEST SET BUILDER
# ───────────────────────────────────────────────────────────────────

def leave_one_out(
    ratings: pd.DataFrame,
    min_ratings: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    For each user with ≥ min_ratings, hold out their single highest-rated item
    as the test positive.

    Returns
    -------
    train, test, ratings
    """
    qualified = ratings.groupby("user_id").filter(lambda x: len(x) >= min_ratings)

    test_rows, train_rows = [], []
    for uid, group in qualified.groupby("user_id"):
        top_item = group.nlargest(1, "rating").iloc[0]
        test_rows.append(top_item)
        train_rows.append(group[group["item_id"] != top_item["item_id"]])

    test  = pd.DataFrame(test_rows).reset_index(drop=True)
    train = pd.concat(train_rows).reset_index(drop=True)
    return train, test, qualified


# ───────────────────────────────────────────────────────────────────
# EVALUATION HELPER
# ───────────────────────────────────────────────────────────────────

def evaluate_model(
    model_name: str,
    recommend_fn,       # callable: user_id → list of item_ids
    test:       pd.DataFrame,
    catalogue:  set,
    k:          int = K,
    max_users:  int = 100,   # cap for speed
) -> dict:
    """
    Run recommend_fn for each user in test set and compute ranking metrics.
    """
    test_users = test["user_id"].unique()[:max_users]

    all_recommended, all_relevant = [], []
    for uid in test_users:
        user_test = test[test["user_id"] == uid]
        relevant  = set(user_test["item_id"].tolist())

        try:
            recs = recommend_fn(uid)           # list-like of item_ids
            all_recommended.append(list(recs)[:k])
            all_relevant.append(relevant)
        except Exception:
            pass   # skip users that error (e.g. not in model)

    if not all_recommended:
        return {m: 0.0 for m in [f"Precision@{k}", f"Recall@{k}", f"NDCG@{k}", "MRR", f"HitRate@{k}", "Coverage"]}

    metrics = compute_all_metrics(all_recommended, all_relevant, catalogue, k=k)
    metrics["model"]   = model_name
    metrics["n_users"] = len(all_recommended)
    return metrics


# ───────────────────────────────────────────────────────────────────
# MAIN
# ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  RECOMMENDATION SYSTEM — EVALUATION RUNNER")
    print(f"  Metrics @ K={K}  |  Leave-One-Out protocol")
    print("=" * 65)

    ratings  = pd.read_csv(DATA_DIR / "ratings.csv")
    items    = pd.read_csv(DATA_DIR / "item_features.csv")
    catalogue = set(ratings["item_id"].unique())

    train, test, _ = leave_one_out(ratings, min_ratings=5)
    print(f"\nTrain: {len(train):,}  |  Test users: {test['user_id'].nunique()}")

    results = []

    # ── 1. User-Based CF ───────────────────────────────────────────
    print("\n[1/4] User-Based CF…")
    ub_cf = UserBasedCF(k=20, similarity="pearson").fit(train)
    results.append(evaluate_model(
        "User-Based CF",
        lambda uid: ub_cf.recommend(uid, n=K)["item_id"].tolist(),
        test, catalogue, K
    ))

    # ── 2. Item-Based CF ───────────────────────────────────────────
    print("[2/4] Item-Based CF…")
    ib_cf = ItemBasedCF(k=30).fit(train)
    results.append(evaluate_model(
        "Item-Based CF",
        lambda uid: ib_cf.recommend(uid, n=K)["item_id"].tolist(),
        test, catalogue, K
    ))

    # ── 3. SVD / Matrix Factorization ─────────────────────────────
    print("[3/4] Funk SVD…")
    svd_train, svd_test = train_test_split(train, test_size=0.1)
    svd = FunkSVD(n_factors=50, n_epochs=10, lr=0.005, reg=0.02).fit(svd_train)
    results.append(evaluate_model(
        "Funk SVD",
        lambda uid: svd.recommend(uid, n=K)["item_id"].tolist(),
        test, catalogue, K
    ))

    # ── 4. Content-Based (TF-IDF) ─────────────────────────────────
    print("[4/4] TF-IDF Content-Based…")
    cb = TFIDFRecommender().fit(items)
    def cb_recommend(uid):
        try:
            return cb.recommend_for_user(uid, train, n=K)["item_id"].tolist()
        except Exception:
            return []
    results.append(evaluate_model("TF-IDF Content-Based", cb_recommend, test, catalogue, K))

    # ── Results table ──────────────────────────────────────────────
    df = pd.DataFrame(results).set_index("model")
    col_order = ["n_users", f"Precision@{K}", f"Recall@{K}",
                 f"NDCG@{K}", "MRR", f"HitRate@{K}", "Coverage"]
    df = df[[c for c in col_order if c in df.columns]]

    print("\n" + "=" * 65)
    print("  RESULTS SUMMARY")
    print("=" * 65)
    print(df.round(4).to_string())
    print("\nHighest scorer per metric:")
    for col in df.columns[1:]:
        best = df[col].idxmax()
        print(f"  {col:<20}: {best}  ({df.loc[best, col]:.4f})")


if __name__ == "__main__":
    main()
