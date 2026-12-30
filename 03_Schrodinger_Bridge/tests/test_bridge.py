import unittest
from itertools import product

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from bridge.paths import brownian, marginals, sample_paths
from bridge.solver import reference_joint, residual, solve
from experiments.run_all import BALANCED, K, START, TARGET


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.fit = solve(K, START, TARGET, 3)

    def test_baseline(self):
        m = reference_joint(K, START, 3)
        assert_allclose(m.sum(0), [.4375, .328125, .171875, .0625])
        q = self.fit.joint
        self.assertEqual(self.fit.status, "converged")
        self.assertEqual(len(self.fit.history), 6)
        self.assertLessEqual(residual(q, START, TARGET), 1e-6)
        self.assertAlmostEqual(q.sum(), 1)
        self.assertTrue((q >= 0).all())
        self.assertTrue((q[m == 0] == 0).all())
        assert_allclose(q[:2, 2:], [[.268776, .231224], [.131224, .368776]], atol=1e-6)

    def test_supported_zeros_and_rerouting(self):
        k = [[.5, .5, 0], [1, 0, 0], [0, 0, 1]]
        # The first augmentation sends mass to 0 that the second row needs.
        fit = solve(k, [.4, .4, .2], [.5, .3, .2], 1)
        self.assertEqual(fit.status, "converged")
        assert_allclose(fit.joint, [[.1, .3, 0], [.4, 0, 0], [0, 0, .2]], atol=1e-6)

    def test_unreachable(self):
        fit = solve(K, START, TARGET, 2)
        self.assertEqual(fit.status, "infeasible")
        self.assertIn("at most 0.5", fit.reason)
        self.assertIsNone(fit.joint)
        self.assertEqual(fit.history, [])

    def test_shared_supply(self):
        k = [[.5, .5, 0], [0, 0, 1], [0, 0, 1]]
        fit = solve(k, [.4, .3, .3], [.3, .3, .4], 1)
        self.assertEqual(fit.status, "infeasible")
        self.assertIn("maximum flow 0.8", fit.reason)

    def test_underflow_is_not_infeasibility(self):
        k = [[1e-200, 1], [0, 1]]
        with self.assertRaisesRegex(FloatingPointError, "underflow"):
            solve(k, [1, 0], [1, 0], 2)

    def test_cap(self):
        fit = solve(K, START, TARGET, 3, cap=1)
        self.assertEqual(fit.status, "iteration_cap")
        assert_allclose(fit.history, [.105951712521])
        self.assertEqual(fit.history[0], residual(fit.joint, START, TARGET))

    def test_boundary(self):
        a, b = [solve(K, START, BALANCED, 2, cap=c) for c in (20, 200)]
        for fit in (a, b):
            self.assertEqual(fit.status, "iteration_cap")
            self.assertGreater(fit.history[-1], 1e-6)
        self.assertLess(b.history[-1], a.history[-1])

    def test_controlled_cases(self):
        for target, steps, expected, sweeps in [(BALANCED, 3, .1781, 6), (TARGET, 4, .2525, 5)]:
            fit = solve(K, START, target, steps)
            self.assertEqual(fit.status, "converged")
            self.assertEqual(len(fit.history), sweeps)
            self.assertAlmostEqual(fit.joint[0, 3], expected, places=4)

    def test_invalid(self):
        defaults = dict(kernel=K, initial=START, terminal=TARGET, steps=3)
        for key, values in dict(kernel=[K[:2], K/2, K*np.nan, [[2, -1], [0, 1]]],
                                initial=[START/2, START[:, None], [1], [np.inf]*4],
                                terminal=[[0, 0, -.1, 1.1], [0, 1]],
                                steps=[True, 0, 1.5], tol=[0, np.nan], cap=[-1, 1.1]).items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    solve(**{**defaults, key: value})

    def test_replay_and_sampling(self):
        second = solve(K, START, TARGET, 3)
        assert_array_equal(second.joint, self.fit.joint)
        self.assertEqual(second.history, self.fit.history)
        paths, pairs = sample_paths(K, second.joint, 3, 20000, np.random.default_rng(42))
        replay, _ = sample_paths(K, second.joint, 3, 20000, np.random.default_rng(42))
        assert_array_equal(paths, replay)
        self.assertEqual(paths.shape, (20000, 4))
        assert_array_equal(paths[:, [0, -1]], pairs)
        self.assertTrue(np.all(K[paths[:, :-1], paths[:, 1:]] > 0))
        empirical = [np.bincount(col, minlength=4)/len(paths) for col in paths.T]
        assert_allclose(empirical, marginals(K, second.joint, 3), atol=.015)
        bd = paths[(pairs == [1, 3]).all(1)]
        self.assertAlmostEqual((bd[:, 1] == 1).mean(), 2/7, delta=.025)

    def test_exact_by_enumeration(self):
        # Independent oracle over all 256 routes, including impossible ones.
        routes = np.array(list(product(range(4), repeat=4)))
        weights = K[routes[:, :-1], routes[:, 1:]].prod(1)
        q = self.fit.joint
        mass = np.zeros(len(routes))
        for i, j in zip(*np.nonzero(q)):
            mask = (routes[:, [0, -1]] == [i, j]).all(1)
            mass[mask] = q[i, j] * weights[mask] / weights[mask].sum()
        exact = [np.bincount(col, weights=mass) for col in routes.T]
        assert_allclose(exact, marginals(K, q, 3))

    def test_brownian(self):
        _, x = brownian()
        assert_allclose(x[:, 0], 0)
        assert_allclose(x[:, -1], 2)
        self.assertGreater(x[:, 50].std(), 0)


if __name__ == "__main__":
    unittest.main()
