import itertools
import random
import sys
import unittest
from collections import Counter
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toi.data import norm_for_dedup, turkish_lower  # noqa: E402
from toi.splits import (  # noqa: E402
    check_spec,
    generate_cell,
    n_unknown,
    r2_solutions,
    r3_count,
    sample_r3,
)

# synthetic taxonomy shaped like MASSIVE: 18 scenarios, 60 intents
SIZES = [7, 6, 5, 5, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1]
TAX = {f"s{j:02d}": [f"s{j:02d}_i{k}" for k in range(n)] for j, n in enumerate(SIZES)}


def brute_r3(tax, u):
    intents = [i for v in tax.values() for i in v]
    return [
        frozenset(c)
        for c in itertools.combinations(intents, u)
        if all(set(v) - set(c) for v in tax.values())
    ]


class TestSplits(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(sum(SIZES), 60)
        self.assertEqual(n_unknown(60, 0.5), 30)
        self.assertEqual(n_unknown(60, 0.75), 15)

    def test_all_cells_valid_distinct_deterministic(self):
        for regime in ("R1", "R2", "R3"):
            for ratio in (0.5, 0.75):
                a = generate_cell(TAX, regime, ratio, 10, seed=7)
                b = generate_cell(TAX, regime, ratio, 10, seed=7)
                self.assertEqual(a, b)
                self.assertEqual(len(a), min(10, a[0]["n_feasible_sets"]))
                self.assertEqual(len({tuple(s["unknown_intents"]) for s in a}), len(a))
                for s in a:
                    check_spec(TAX, s)

    def test_r2_solutions_exact(self):
        sols = r2_solutions(TAX, 15)
        brute = [
            frozenset(c)
            for r in range(1, 19)
            for c in itertools.combinations(TAX, r)
            if sum(len(TAX[s]) for s in c) == 15
        ]
        self.assertEqual(set(sols), set(brute))
        self.assertEqual(len(sols), len(set(sols)))

    def test_r3_count_matches_bruteforce_small(self):
        small = {"a": ["a1", "a2", "a3"], "b": ["b1", "b2"], "c": ["c1"], "d": ["d1", "d2"]}
        for u in range(0, 6):
            self.assertEqual(r3_count(small, u), len(brute_r3(small, u)))

    def test_r3_sampler_is_uniform_small(self):
        small = {"a": ["a1", "a2", "a3"], "b": ["b1", "b2"], "c": ["c1"], "d": ["d1", "d2"]}
        u = 3
        support = brute_r3(small, u)
        rng = random.Random(0)
        n = 20000
        counts = Counter(sample_r3(small, u, rng) for _ in range(n))
        self.assertEqual(set(counts), set(support))
        expected = n / len(support)
        chi2 = sum((counts[s] - expected) ** 2 / expected for s in support)
        # df = len(support)-1 = 15; chi2 critical at p=0.001 is ~37.7
        self.assertLess(chi2, 37.7)

    def test_turkish_lower(self):
        self.assertEqual(turkish_lower("IŞIK İSTANBUL"), "ışık istanbul")
        self.assertEqual(norm_for_dedup("  Alarmı   KUR "), "alarmı kur")


if __name__ == "__main__":
    unittest.main()
