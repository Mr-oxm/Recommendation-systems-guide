"""
test_content_based.py
─────────────────────
Tests for TF-IDF content-based recommender.
"""

import pytest
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from content_based.tfidf_recommender import TFIDFRecommender, build_item_corpus


@pytest.fixture
def small_items():
    return pd.DataFrame({
        "item_id": [1, 2, 3, 4, 5],
        "title":   ["Movie_1", "Movie_2", "Movie_3", "Movie_4", "Movie_5"],
        "genre":   ["Action", "Action", "Comedy", "Drama", "Action"],
        "year":    [2010, 2015, 2010, 2020, 2018],
        "avg_rating": [4.0, 3.5, 4.2, 3.8, 4.1],
        "popularity": [1000, 2000, 500, 800, 1500],
        "tags":    [
            "action-packed|blockbuster",
            "action-packed|sequel",
            "family-friendly|indie",
            "slow-burn|oscar-winner",
            "action-packed|blockbuster|star-wars",
        ],
    })


@pytest.fixture
def small_ratings():
    return pd.DataFrame({
        "user_id": [1, 1, 1, 2, 2],
        "item_id": [1, 2, 3, 3, 4],
        "rating":  [5, 4, 3, 5, 4],
        "timestamp": [0] * 5,
    })


@pytest.fixture
def fitted_model(small_items):
    model = TFIDFRecommender(max_features=500)
    model.fit(small_items)
    return model


class TestItemCorpus:
    def test_length(self, small_items):
        corpus = build_item_corpus(small_items)
        assert len(corpus) == len(small_items)

    def test_genre_repeated(self, small_items):
        corpus = build_item_corpus(small_items)
        assert corpus.iloc[0].count("Action") >= 3   # repeated 3×


class TestTFIDFRecommender:
    def test_fit_sets_matrix(self, fitted_model):
        assert fitted_model.tfidf_matrix is not None
        assert fitted_model.sim_matrix is not None

    def test_similarity_matrix_shape(self, small_items, fitted_model):
        n = len(small_items)
        assert fitted_model.sim_matrix.shape == (n, n)

    def test_similarity_range(self, fitted_model):
        sim = fitted_model.sim_matrix
        assert sim.min() >= -0.01
        assert sim.max() <=  1.01

    def test_similar_items_excludes_self(self, fitted_model):
        recs = fitted_model.similar_to_item(item_id=1, n=5)
        assert 1 not in recs["item_id"].values

    def test_similar_items_sorted(self, fitted_model):
        recs = fitted_model.similar_to_item(item_id=1, n=5)
        sims = recs["similarity"].values
        assert all(sims[i] >= sims[i+1] for i in range(len(sims)-1))

    def test_action_movies_cluster(self, fitted_model):
        # Action items 1, 2, 5 should be more similar to each other
        sim = fitted_model.similar_to_item(item_id=1, n=3)
        assert set([2, 5]) & set(sim["item_id"].values), \
               "Action movies not clustering together"

    def test_recommend_user_excludes_seen(self, fitted_model, small_ratings):
        seen  = set(small_ratings[small_ratings["user_id"] == 1]["item_id"])
        recs  = fitted_model.recommend_for_user(1, small_ratings, n=10)
        rec_ids = set(recs["item_id"].values)
        assert len(seen & rec_ids) == 0

    def test_unknown_item_raises(self, fitted_model):
        with pytest.raises(ValueError):
            fitted_model.similar_to_item(item_id=9999)
