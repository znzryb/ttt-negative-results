"""Run with python -m unittest from this study directory."""

import json
import unittest

import numpy as np

from reproduce import SUMMARY, gate_probability, reconstruct, verify


class TestGate(unittest.TestCase):
    def test_empty_reference_closes_gate(self):
        np.testing.assert_array_equal(gate_probability([], [-1, 2], 0.1), [0, 0])

    def test_ties_share_randomized_rank(self):
        # The cutoff is 2. Two reference ties and the test score share one slot.
        p = gate_probability([4, 2, 1, 2], [0, 2, 3], 0.4)
        np.testing.assert_allclose(p, [1, 1 / 3, 0])


class TestStudy(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(SUMMARY.read_text(encoding="utf-8"))

    def test_published_result(self):
        p, results, benefit = verify(self.data)
        self.assertAlmostEqual(p.sum(), 18.8)
        self.assertEqual(results["gate-off"]["ties"], 75)
        self.assertFalse(benefit)

    def test_corrupted_probability(self):
        self.data["gate"]["prob"][0] = -1
        with self.assertRaisesRegex(ValueError, "gate probabilities"):
            reconstruct(self.data)

    def test_missing_or_nonfinite_book(self):
        values = self.data["comparisons"]["learned-off"]["per_book"]
        values[0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            reconstruct(self.data)
        values.pop(0)
        with self.assertRaisesRegex(ValueError, "exactly 96"):
            reconstruct(self.data)

    def test_incorrect_interval(self):
        self.data["comparisons"]["gate-off"]["ci"][0] -= 1
        with self.assertRaisesRegex(ValueError, "gate-off ci"):
            verify(self.data)


if __name__ == "__main__":
    unittest.main()
