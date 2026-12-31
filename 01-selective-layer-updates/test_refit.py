"""Sanity checks for the window-level refit."""

import unittest

import numpy as np

from refit import SHAPES, predict, refit, validate


class TestRefit(unittest.TestCase):
    def test_constant_features_preserve_layer_means(self):
        x = np.ones((2, 4, 6, 13))
        y = np.arange(48).reshape(2, 4, 6)
        np.testing.assert_allclose(predict(x, y, x[0, 0], 13), y.mean((0, 1)))

    def test_masked_columns_do_not_change_prediction(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(3, 4, 6, 13))
        y = rng.normal(size=(3, 4, 6))
        masked = x.copy()
        masked[..., 10:] = 0
        np.testing.assert_allclose(predict(x, y, x, 10), predict(masked, y, x, 13))

    def test_malformed_windows(self):
        arrays = {name: np.zeros(shape) for name, shape in SHAPES.items()}
        arrays["test_y"][0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "test_y"):
            validate(arrays)
        arrays["test_y"] = arrays["test_y"][1:]
        with self.assertRaisesRegex(ValueError, "test_y"):
            validate(arrays)

    def test_released_windows(self):
        self.assertEqual(refit(), (90, 453, 29))


if __name__ == "__main__":
    unittest.main()
