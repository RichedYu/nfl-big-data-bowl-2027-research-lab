import unittest

import numpy as np
from sklearn.linear_model import Ridge

from src.geometry import compact, signature


class CompactTests(unittest.TestCase):
    def setUp(self):
        self.paths = np.random.default_rng(39).normal(size=(40, 9, 3)).cumsum(1)
        self.paths[..., 0] = np.arange(9) / 10

    def test_reconstruction_and_streaming(self):
        self.assertEqual(np.linalg.matrix_rank(compact.BASIS), 8)
        for scale in (.05, 1, 50):
            path = self.paths * np.array([1, scale, scale])
            sig = signature.encode(path, 3)
            z = compact.encode(path)
            np.testing.assert_allclose(compact.expand(z), signature.log_features(sig), atol=2e-8)
            for a, b in zip(compact.to_signature(z), sig):
                np.testing.assert_allclose(a, b, atol=2e-8)
            result = compact.compose(compact.encode(path[:, :5]), compact.encode(path[:, 4:]))
            np.testing.assert_allclose(result, z, atol=2e-8)
            np.testing.assert_allclose(compact.encode(path + [9, 20, -4]), z, atol=2e-8)

    def test_metric_matched_ridge(self):
        x = compact.expand(compact.encode(self.paths))
        scale = x[:30].std(0)
        active = scale > 1e-12
        z = (x[:, active] - x[:30, active].mean(0)) / scale[active]
        q = compact.matched_rotator(scale, active)
        y = self.paths[:, -1, 1:3] ** 2
        a = Ridge(2).fit(z[:30], y[:30]).predict(z[30:])
        b = Ridge(2).fit(z[:30] @ q, y[:30]).predict(z[30:] @ q)
        np.testing.assert_allclose(a, b, atol=1e-12)
