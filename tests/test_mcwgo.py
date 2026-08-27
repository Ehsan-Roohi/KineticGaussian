from __future__ import annotations

import unittest

import numpy as np
import torch

from kgfr.mcwgo import (
    FrozenPhaseGaussianMixture,
    GaussianComponents,
    gaussian_rbf_weights,
    gaussian_w2_cost,
    project_discrete_rho_u_temperature,
    sinkhorn_plan,
    transport_sparsification_audit,
    wasserstein_interpolant,
)


class MCWGOTest(unittest.TestCase):
    def test_sinkhorn_marginals(self) -> None:
        left = np.array([0.25, 0.75])
        right = np.array([0.60, 0.40])
        cost = np.array([[0.0, 1.0], [1.0, 0.0]])
        plan, status = sinkhorn_plan(left, right, cost, epsilon=0.2, tolerance=1.0e-10)
        self.assertTrue(np.allclose(plan.sum(axis=1), left, atol=2.0e-8))
        self.assertTrue(np.allclose(plan.sum(axis=0), right, atol=2.0e-8))
        self.assertLess(status["marginal_residual"], 2.0e-8)
        sparsification = transport_sparsification_audit(plan, max_components=2)
        self.assertEqual(sparsification["retained_pair_count"], 2)
        self.assertGreater(sparsification["retained_plan_mass_fraction"], 0.0)
        self.assertLessEqual(sparsification["retained_plan_mass_fraction"], 1.0)

    def test_single_gaussian_wasserstein_midpoint(self) -> None:
        left = GaussianComponents(
            means=np.array([[0.0, 0.0]]),
            covariances=np.array([np.eye(2)]),
            masses=np.array([2.0]),
            total_mass=2.0,
        )
        right = GaussianComponents(
            means=np.array([[2.0, -2.0]]),
            covariances=np.array([4.0 * np.eye(2)]),
            masses=np.array([8.0]),
            total_mass=8.0,
        )
        cost = gaussian_w2_cost(left, right, chunk=1, device="cpu")
        # ||mu_0-mu_1||^2 = 8 and the 2-D covariance term is 2.
        self.assertAlmostEqual(float(cost[0, 0]), 10.0, places=8)
        midpoint = wasserstein_interpolant(left, right, 0.5, np.ones((1, 1)), max_components=1)
        self.assertTrue(np.allclose(midpoint.means[0], [1.0, -1.0]))
        self.assertTrue(np.allclose(midpoint.covariances[0], 2.25 * np.eye(2), atol=1.0e-9))
        self.assertAlmostEqual(midpoint.total_mass, 4.0, places=10)
        decoder = FrozenPhaseGaussianMixture(midpoint)
        prediction = decoder(torch.tensor([[1.0, -1.0], [0.0, 0.0]]))
        self.assertEqual(tuple(prediction.shape), (2,))
        self.assertTrue(torch.isfinite(prediction).all())

    def test_rbf_weights_are_local_and_range_guarded(self) -> None:
        weights = gaussian_rbf_weights(3.0, [2.0, 3.0, 5.0], length_scale=0.5)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=12)
        self.assertEqual(int(np.argmax(weights)), 1)
        with self.assertRaises(ValueError):
            gaussian_rbf_weights(7.0, [2.0, 3.0, 5.0], length_scale=0.5)

    def test_positive_moment_projection(self) -> None:
        axis = np.linspace(-6.0, 6.0, 61)
        vx, vy, vz = np.meshgrid(axis, axis[::3], axis[::3], indexing="ij")
        velocity = np.column_stack([vx.ravel(), vy.ravel(), vz.ravel()])
        spacing = float(axis[1] - axis[0])
        weights = np.full(len(velocity), spacing * (3.0 * spacing) ** 2)
        base = np.exp(-0.5 * np.sum(velocity * velocity, axis=1))
        projected, status = project_discrete_rho_u_temperature(
            base,
            velocity,
            weights,
            target_rho=2.2,
            target_ux=0.7,
            target_temperature=1.4,
            tolerance=1.0e-9,
        )
        self.assertTrue(np.all(projected > 0.0))
        self.assertTrue(status["converged"])
        self.assertLess(status["relative_residual"], 2.0e-7)


if __name__ == "__main__":
    unittest.main()
