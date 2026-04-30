"""
tfidf_recommender.py
────────────────────
Content-Based Filtering using TF-IDF + Cosine Similarity

CONCEPT
───────
  Build a profile of each item using its textual features (genre, tags,
  description). Recommend items whose profiles are most similar to
  items the user has already liked.

NO USER-TO-USER INTERACTIONS NEEDED — purely item features.
Great for cold-start on the item side.

MATH: TF-IDF
────────────
  TF(t, d)  = (number of times term t appears in doc d) /
               (total terms in d)

  IDF(t, D) = log(N / df(t))
              where N = total docs, df(t) = docs containing t

  TF-IDF(t, d) = TF(t, d) · IDF(t, D)

  → Rare terms that appear in fewer documents get higher weight.
  → Common filler words (stop words) get near-zero weight.

COSINE SIMILARITY between item vectors:
  sim(i, j) = (vecᵢ · vecⱼ) / (‖vecᵢ‖ · ‖vecⱼ‖)

RECOMMENDATION
──────────────
  1. Build item-profile matrix via TF-IDF on genre + tags + year
  2. Compute all-pairs cosine similarity
  3. For a target user, find their top-rated items
  4. Average their TF-IDF vectors → user profile
  5. Score all unseen items by cosine(user_profile, item_vec)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Optional, List

DATA_DIR = Path(__file__).parent.parent / "data"


# ═══════════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════════

def load_items(path: Path = DATA_DIR / "item_features.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def load_ratings(path: Path = DATA_DIR / "ratings.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def build_item_corpus(items: pd.DataFrame) -> pd.Series:
    """
    Create a text 'document' for each item by concatenating all features.
    The richer this document, the better the content model.

    Output: Series[item_id → text_document]
    """
    # Repeat genre 3× to give it more weight in TF-IDF
    items = items.copy()
    items["genre_str"] = (items["genre"] + " ") * 3
    items["year_str"]  = "year_" + items["year"].astype(str)  # treat year as token
    items["tags_clean"] = items["tags"].str.replace("|", " ", regex=False)

    corpus = (
        items["genre_str"]
        + " " + items["year_str"]
        + " " + items["tags_clean"]
    )
    corpus.index = items["item_id"]
    return corpus


# ═══════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════

class TFIDFRecommender:
    """
    Content-based recommender using TF-IDF item profiles.

    Parameters
    ----------
    max_features : Vocabulary size cap for TF-IDF
    ngram_range  : N-gram range (1,1)=unigrams, (1,2)=uni+bigrams
    min_df       : Minimum document frequency for a term to be included
    """

    def __init__(
        self,
        max_features: int  = 5000,
        ngram_range:  tuple = (1, 2),
        min_df:       int   = 1,
    ):
        self.vectoriser = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            sublinear_tf=True,         # apply log(1+tf) instead of raw tf
        )
        self.item_ids:    Optional[List[int]]   = None
        self.tfidf_matrix: Optional[np.ndarray] = None
        self.sim_matrix:   Optional[np.ndarray] = None

    # ── fit ───────────────────────────────────────────────────────

    def fit(self, items: pd.DataFrame) -> "TFIDFRecommender":
        """
        Build the TF-IDF matrix and pairwise cosine similarity.

        Parameters
        ----------
        items : item_features DataFrame with columns: item_id, genre, tags, year
        """
        corpus        = build_item_corpus(items)
        self.item_ids = list(corpus.index)

        self.tfidf_matrix = self.vectoriser.fit_transform(corpus.values)
        print(f"TF-IDF matrix: {self.tfidf_matrix.shape[0]} items × "
              f"{self.tfidf_matrix.shape[1]} features")

        # Pairwise cosine (dense at this scale; use sparse for millions of items)
        self.sim_matrix = cosine_similarity(self.tfidf_matrix, dense_output=True)
        print("✅ Similarity matrix computed.")
        return self

    # ── similar items (item-to-item) ──────────────────────────────

    def similar_to_item(self, item_id: int, n: int = 10) -> pd.DataFrame:
        """
        Find N most content-similar items to item_id.
        Classic 'more like this' / 'because you watched' feature.
        """
        if item_id not in self.item_ids:
            raise ValueError(f"Item {item_id} not found.")
        idx   = self.item_ids.index(item_id)
        sims  = self.sim_matrix[idx]

        df = pd.DataFrame({
            "item_id":    self.item_ids,
            "similarity": sims,
        })
        return df[df["item_id"] != item_id]\
               .sort_values("similarity", ascending=False)\
               .head(n).reset_index(drop=True)

    # ── recommend for user (user profile approach) ────────────────

    def recommend_for_user(
        self,
        user_id:   int,
        ratings:   pd.DataFrame,
        n:         int   = 10,
        min_rating: float = 3.5,
    ) -> pd.DataFrame:
        """
        Build a user profile from their liked items, then find most
        similar unseen items.

        Parameters
        ----------
        user_id    : target user
        ratings    : all ratings DataFrame [user_id, item_id, rating]
        n          : number of recommendations
        min_rating : threshold to qualify an item as 'liked'
        """
        user_ratings = ratings[
            (ratings["user_id"] == user_id) &
            (ratings["rating"]  >= min_rating)
        ]

        if user_ratings.empty:
            raise ValueError(f"User {user_id} has no ratings ≥ {min_rating}.")

        liked_items = user_ratings["item_id"].tolist()
        seen_items  = set(ratings[ratings["user_id"] == user_id]["item_id"])

        # Build user profile: weighted average of TF-IDF vectors of liked items
        idx_list = [
            self.item_ids.index(i) for i in liked_items
            if i in self.item_ids
        ]
        if not idx_list:
            raise ValueError("No liked items found in item catalogue.")

        weights = user_ratings[user_ratings["item_id"].isin(liked_items)]\
                  .set_index("item_id")["rating"].reindex(
                      [self.item_ids[i] for i in idx_list]
                  ).fillna(min_rating).values

        # Weighted centroid of liked-item TF-IDF vectors
        liked_vecs   = self.tfidf_matrix[idx_list]          # sparse matrix rows
        user_profile = np.asarray(
            liked_vecs.multiply(weights[:, None]).sum(axis=0)
        ).flatten()
        user_profile /= (np.linalg.norm(user_profile) + 1e-10)

        # Cosine between profile and each item
        all_vecs = self.tfidf_matrix.toarray()
        norms    = np.linalg.norm(all_vecs, axis=1, keepdims=True) + 1e-10
        scores   = (all_vecs / norms) @ user_profile

        df = pd.DataFrame({
            "item_id": self.item_ids,
            "score":   scores,
        })
        df = df[~df["item_id"].isin(seen_items)]
        return df.sort_values("score", ascending=False).head(n).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════
# DEMO
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print(" TF-IDF CONTENT-BASED RECOMMENDER — DEMO")
    print("=" * 55)

    items   = load_items()
    ratings = load_ratings()
    print(f"\nItems: {len(items)} | Users: {ratings['user_id'].nunique()}")

    model = TFIDFRecommender(max_features=3000, ngram_range=(1, 2))
    model.fit(items)

    # Item-to-item similarity
    test_item = items["item_id"].iloc[0]
    genre     = items.set_index("item_id").loc[test_item, "genre"]
    similar   = model.similar_to_item(test_item, n=5)
    print(f"\nItems similar to item {test_item} (genre={genre}):")
    info = items.set_index("item_id")[["title", "genre", "tags"]]
    for _, row in similar.iterrows():
        i = row["item_id"]
        print(f"  [{row['similarity']:.3f}] {info.loc[i,'title']} "
              f"({info.loc[i,'genre']}) — {info.loc[i,'tags'][:50]}")

    # User recommendation
    test_user = ratings["user_id"].value_counts().index[0]
    recs = model.recommend_for_user(test_user, ratings, n=10)
    print(f"\nTop-10 content-based recs for user {test_user}:")
    print(recs.to_string(index=False))
