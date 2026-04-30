"""
test_user_based_cf.py
─────────────────────
Unit + integration tests for User-Based Collaborative Filtering.

Run with:  pytest 01_collaborative_filtering/tests/ -v
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from collaborative_filtering.user_based_cf import (
    UserBasedCF,
    build_user_item_matrix,
    pearson_similarity_matrix,
    cosine_similarity_matrix,
)


# ═══════════════════════════════════════════════════════════════════
# FIXTURES
# ═══════════════════════════════════════════════════════════════════

@pytest.fixture
def small_ratings():
    """Minimal, hand-crafted rating matrix for deterministic tests."""
    return pd.DataFrame({
        "user_id": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
        "item_id": [1, 2, 3, 1, 2, 4, 2, 3, 4, 1, 3],
        "rating":  [5, 4, 1, 4, 5, 3, 4, 5, 2, 1, 4],
        "timestamp": [0]*11,
    })


@pytest.fixture
def fitted_model(small_ratings):
    model = UserBasedCF(k=3, similarity="pearson")
    model.fit(small_ratings)
    return model, small_ratings


# ═══════════════════════════════════════════════════════════════════
# UNIT TESTS: matrix building
# ═══════════════════════════════════════════════════════════════════

class TestBuildMatrix:
    def test_shape(self, small_ratings):
        matrix = build_user_item_matrix(small_ratings)
        n_users = small_ratings["user_id"].nunique()
        n_items = small_ratings["item_id"].nunique()
        assert matrix.shape == (n_users, n_items)

    def test_rated_values_preserved(self, small_ratings):
        matrix = build_user_item_matrix(small_ratings)
        # User 1 rated item 1 with 5
        assert matrix.loc[1, 1] == 5.0

    def test_unrated_is_nan(self, small_ratings):
        matrix = build_user_item_matrix(small_ratings)
        # User 1 has no rating for item 4
        assert np.isnan(matrix.loc[1, 4])


# ═══════════════════════════════════════════════════════════════════
# UNIT TESTS: similarity matrix
# ═══════════════════════════════════════════════════════════════════

class TestSimilarityMatrix:
    def test_pearson_diagonal_is_one(self, small_ratings):
        matrix = build_user_item_matrix(small_ratings)
        sim    = pearson_similarity_matrix(matrix)
        diag   = np.diag(sim.values)
        assert np.allclose(diag, 1.0, atol=1e-6)

    def test_pearson_is_symmetric(self, small_ratings):
        matrix = build_user_item_matrix(small_ratings)
        sim    = pearson_similarity_matrix(matrix)
        assert np.allclose(sim.values, sim.values.T, atol=1e-6)

    def test_cosine_range(self, small_ratings):
        matrix = build_user_item_matrix(small_ratings)
        sim    = cosine_similarity_matrix(matrix)
        assert sim.values.min() >= -1.0 - 1e-6
        assert sim.values.max() <=  1.0 + 1e-6


# ═══════════════════════════════════════════════════════════════════
# INTEGRATION TESTS: full model
# ═══════════════════════════════════════════════════════════════════

class TestUserBasedCF:
    def test_fit_sets_matrix(self, fitted_model):
        model, _ = fitted_model
        assert model.matrix is not None
        assert model.sim_matrix is not None

    def test_recommend_returns_correct_columns(self, fitted_model):
        model, _ = fitted_model
        recs = model.recommend(user_id=1, n=3)
        assert set(recs.columns) == {"item_id", "predicted_rating"}

    def test_recommend_top_n_length(self, fitted_model):
        model, _ = fitted_model
        recs = model.recommend(user_id=1, n=2)
        assert len(recs) <= 2

    def test_recommend_no_already_rated(self, fitted_model):
        model, ratings = fitted_model
        recs    = model.recommend(user_id=1, n=10)
        rated   = set(ratings[ratings["user_id"] == 1]["item_id"])
        rec_ids = set(recs["item_id"])
        assert len(rated & rec_ids) == 0, "Model recommended already-rated items"

    def test_recommend_sorted_descending(self, fitted_model):
        model, _ = fitted_model
        recs = model.recommend(user_id=1, n=10)
        scores = recs["predicted_rating"].values
        assert all(scores[i] >= scores[i+1] for i in range(len(scores)-1)), \
               "Recommendations not sorted descending"

    def test_rating_prediction_range(self, fitted_model):
        model, _ = fitted_model
        pred = model.predict_rating(user_id=1, item_id=4)
        assert 1.0 <= pred <= 5.0

    def test_unknown_user_returns_fallback(self, fitted_model):
        model, _ = fitted_model
        pred = model.predict_rating(user_id=9999, item_id=1)
        assert isinstance(pred, float)

    def test_cosine_variant(self, small_ratings):
        model = UserBasedCF(k=3, similarity="cosine")
        model.fit(small_ratings)
        recs = model.recommend(user_id=2, n=5)
        assert len(recs) > 0

    def test_unknown_user_recommend_raises(self, fitted_model):
        model, _ = fitted_model
        with pytest.raises(ValueError):
            model.recommend(user_id=9999)


# ═══════════════════════════════════════════════════════════════════
# PERFORMANCE SANITY ON DUMMY DATA
# ═══════════════════════════════════════════════════════════════════

class TestOnDummyData:
    @pytest.fixture(autouse=True)
    def load_data(self):
        data_path = Path(__file__).parent.parent.parent / "data" / "ratings.csv"
        if not data_path.exists():
            pytest.skip("Dummy data not generated — run data/generate_dummy_data.py")
        self.ratings = pd.read_csv(data_path)

    def test_fit_and_recommend_real_data(self):
        model = UserBasedCF(k=20).fit(self.ratings)
        uid   = self.ratings["user_id"].iloc[0]
        recs  = model.recommend(uid, n=10)
        assert len(recs) > 0
        assert recs["predicted_rating"].between(1, 5).all()
