"""
test_metrics.py
───────────────
Tests for all evaluation metrics in metrics.py

These are PURE LOGIC tests — no model needed.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from evaluation.metrics import (
    precision_at_k, recall_at_k, f1_at_k,
    ndcg_at_k, reciprocal_rank, mean_reciprocal_rank,
    hit_rate_at_k, coverage, rmse, mae,
    compute_all_metrics,
)


class TestPrecisionAtK:
    def test_all_relevant(self):
        assert precision_at_k([1, 2, 3], {1, 2, 3}, k=3) == 1.0

    def test_none_relevant(self):
        assert precision_at_k([1, 2, 3], {4, 5, 6}, k=3) == 0.0

    def test_half_relevant(self):
        assert precision_at_k([1, 2, 3, 4], {1, 3}, k=4) == pytest.approx(0.5)

    def test_k_larger_than_list(self):
        # Should still use K as denominator even if list is shorter
        result = precision_at_k([1, 2], {1, 2, 3}, k=10)
        assert result == pytest.approx(2 / 10)

    def test_k_zero(self):
        assert precision_at_k([1, 2], {1}, k=0) == 0.0


class TestRecallAtK:
    def test_all_found(self):
        assert recall_at_k([1, 2, 3], {1, 2, 3}, k=3) == 1.0

    def test_none_found(self):
        assert recall_at_k([1, 2, 3], {4, 5}, k=3) == 0.0

    def test_partial(self):
        assert recall_at_k([1, 2, 3], {1, 4, 5}, k=3) == pytest.approx(1/3)

    def test_empty_relevant(self):
        assert recall_at_k([1, 2], set(), k=2) == 0.0


class TestNDCGAtK:
    def test_perfect_ndcg(self):
        # When recommended list starts with all relevant items
        assert ndcg_at_k([1, 2, 3], {1, 2, 3}, k=3) == pytest.approx(1.0)

    def test_zero_ndcg(self):
        assert ndcg_at_k([4, 5, 6], {1, 2, 3}, k=3) == 0.0

    def test_position_matters(self):
        # Relevant item at rank 1 vs rank 3 — rank 1 should give higher score
        ndcg_first = ndcg_at_k([1, 4, 5], {1}, k=3)
        ndcg_last  = ndcg_at_k([4, 5, 1], {1}, k=3)
        assert ndcg_first > ndcg_last

    def test_ndcg_range(self):
        recs = [1, 2, 3, 4, 5]
        rel  = {1, 3, 5}
        score = ndcg_at_k(recs, rel, k=5)
        assert 0.0 <= score <= 1.0


class TestReciprocalRank:
    def test_first_rank(self):
        assert reciprocal_rank([1, 2, 3], {1}) == pytest.approx(1.0)

    def test_second_rank(self):
        assert reciprocal_rank([4, 1, 3], {1}) == pytest.approx(0.5)

    def test_not_found(self):
        assert reciprocal_rank([4, 5, 6], {1}) == 0.0


class TestMRR:
    def test_perfect(self):
        all_recs = [[1, 2], [1, 2], [1, 2]]
        all_rel  = [{1}, {1}, {1}]
        assert mean_reciprocal_rank(all_recs, all_rel) == pytest.approx(1.0)

    def test_mixed(self):
        all_recs = [[1], [2, 1]]
        all_rel  = [{1}, {1}]
        mrr = mean_reciprocal_rank(all_recs, all_rel)
        assert mrr == pytest.approx((1.0 + 0.5) / 2)


class TestHitRate:
    def test_all_hit(self):
        all_recs = [[1, 2], [3, 4]]
        all_rel  = [{1}, {3}]
        assert hit_rate_at_k(all_recs, all_rel, k=2) == 1.0

    def test_none_hit(self):
        all_recs = [[1, 2], [3, 4]]
        all_rel  = [{9}, {9}]
        assert hit_rate_at_k(all_recs, all_rel, k=2) == 0.0


class TestCoverage:
    def test_full_coverage(self):
        all_recs = [[1, 2], [3, 4]]
        cat      = {1, 2, 3, 4}
        assert coverage(all_recs, cat) == 1.0

    def test_partial_coverage(self):
        all_recs = [[1, 2], [1, 2]]
        cat      = {1, 2, 3, 4}
        assert coverage(all_recs, cat) == pytest.approx(2 / 4)


class TestRatingMetrics:
    def test_rmse_zero(self):
        v = np.array([1.0, 2.0, 3.0])
        assert rmse(v, v) == pytest.approx(0.0)

    def test_mae_zero(self):
        v = np.array([1.0, 2.0, 3.0])
        assert mae(v, v) == pytest.approx(0.0)

    def test_rmse_known_value(self):
        actual    = np.array([0.0, 0.0])
        predicted = np.array([1.0, 1.0])
        assert rmse(actual, predicted) == pytest.approx(1.0)

    def test_rmse_gt_mae_for_large_errors(self):
        actual    = np.array([0.0] * 10)
        predicted = np.array([1.0] * 9 + [10.0])   # one big outlier
        assert rmse(actual, predicted) > mae(actual, predicted)


class TestComputeAllMetrics:
    def test_returns_all_keys(self):
        recs = [[1, 2]]
        rel  = [{1}]
        cat  = {1, 2, 3}
        m    = compute_all_metrics(recs, rel, cat, k=2)
        for key in ["Precision@2", "Recall@2", "F1@2", "NDCG@2", "MRR",
                    "HitRate@2", "Coverage"]:
            assert key in m

    def test_mismatched_raises(self):
        with pytest.raises(AssertionError):
            compute_all_metrics([[1]], [{1}, {2}], {1}, k=1)
