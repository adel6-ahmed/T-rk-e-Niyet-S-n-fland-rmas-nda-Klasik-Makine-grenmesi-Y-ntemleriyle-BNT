import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toi.evaluate import UNK, conformal_pvalues, evaluate, oscr  # noqa: E402
from toi.models import GMMModel, KNNModel  # noqa: E402


class TestConformal(unittest.TestCase):
    def test_pvalue_formula_and_ties(self):
        cal = np.array([1.0, 2.0, 2.0, 3.0])
        p = conformal_pvalues(cal, np.array([0.0, 2.0, 3.0, 4.0]))
        np.testing.assert_allclose(p, [5 / 5, 4 / 5, 2 / 5, 1 / 5])

    def test_marginal_coverage_on_exchangeable_data(self):
        rng = np.random.default_rng(0)
        alpha, rej = 0.05, []
        for _ in range(400):
            s = rng.normal(size=301)
            p = conformal_pvalues(s[:300], s[300:])
            rej.append(p[0] <= alpha)
        self.assertLess(np.mean(rej), alpha + 0.03)


class TestMetrics(unittest.TestCase):
    def test_perfect_detector(self):
        y = np.array(["a", "a", "b", "b", "u1", "u1", "u2"], dtype=object)
        pred = np.array(["a", "a", "b", "b", "a", "b", "a"], dtype=object)
        scores = np.array([0.1, 0.2, 0.1, 0.3, 0.9, 0.8, 0.95])
        p = conformal_pvalues(np.array([0.1, 0.2, 0.3, 0.25] * 10), scores)
        r = evaluate(y, pred, scores, p, {"u1", "u2", "u3"}, alpha=0.05)
        self.assertEqual(r["n_unknown_intents_measured"], 2)  # u3 has no test support
        self.assertEqual(r["unknown_macro_recall"], 1.0)
        self.assertEqual(r["known_acceptance"], 1.0)
        self.assertEqual(r["auroc"], 1.0)
        self.assertAlmostEqual(r["oscr"], 1.0)
        self.assertEqual(r["known_macro_f1"], 1.0)

    def test_oscr_random_is_about_acc_over_two(self):
        rng = np.random.default_rng(1)
        n = 4000
        known = np.r_[np.ones(n, bool), np.zeros(n, bool)]
        scores = rng.random(2 * n)
        correct = rng.random(n) < 0.8
        self.assertAlmostEqual(oscr(known, correct, scores), 0.4, delta=0.03)


class TestModels(unittest.TestCase):
    def test_gmm_scores_far_points_higher(self):
        rng = np.random.default_rng(0)
        X = np.r_[rng.normal(0, 1, (50, 3)), rng.normal(5, 1, (50, 3))]
        y = np.array(["a"] * 50 + ["b"] * 50)
        m = GMMModel(10.0).fit(X, y)
        lab, s = m.predict_and_score(np.array([[0, 0, 0], [5, 5, 5], [30, 30, 30.0]]))
        self.assertEqual(list(lab[:2]), ["a", "b"])
        self.assertGreater(s[2], s[0])
        self.assertGreater(s[2], s[1])

    def test_knn_vote_and_score(self):
        X = np.array([[1, 0], [0.99, 0.1], [0, 1], [0.1, 0.99]])
        y = np.array(["a", "a", "b", "b"])
        m = KNNModel(2).fit(X, y)
        lab, s = m.predict_and_score(np.array([[1, 0.05], [-1, -1.0]]))
        self.assertEqual(lab[0], "a")
        self.assertGreater(s[1], s[0])


if __name__ == "__main__":
    unittest.main()
