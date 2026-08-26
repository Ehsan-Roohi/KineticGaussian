from __future__ import annotations

import unittest

import torch

from kgfr.conditional_models import ConditionalPhaseGaussianMixture


class LocalConditioningTest(unittest.TestCase):
    def test_hat_basis_is_local_and_partitions_unity(self) -> None:
        model = ConditionalPhaseGaussianMixture(
            num_kernels=8, variant="xvx", mach_basis="local_linear",
            mach_anchors=[-1.0, -0.4, 0.2, 1.0],
        )
        phi = model.mach_features(torch.tensor([-1.0, -0.1, 1.0]))
        self.assertTrue(torch.allclose(phi.sum(1), torch.ones(3)))
        self.assertEqual(int(torch.count_nonzero(phi[1])), 2)
        self.assertTrue(torch.allclose(phi[0], torch.tensor([1., 0., 0., 0.])))
        self.assertTrue(torch.allclose(phi[2], torch.tensor([0., 0., 0., 1.])))

    def test_forward_gradient_and_matched_budget(self) -> None:
        model = ConditionalPhaseGaussianMixture(
            num_kernels=16, variant="xvx", mach_basis="local_linear",
            mach_anchors=[-1.0, -0.5, 0.25, 1.0],
        )
        z = torch.rand(31, 4) * 2.0 - 1.0
        value = model(torch.tensor(0.0), z)
        self.assertTrue(torch.isfinite(value).all())
        value.square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        self.assertEqual(model.parameter_count(), 16 * 10 * 4)

    def test_extrapolation_is_rejected(self) -> None:
        model = ConditionalPhaseGaussianMixture(
            num_kernels=4, variant="diag", mach_basis="local_linear",
            mach_anchors=[-1.0, 0.0, 1.0],
        )
        with self.assertRaisesRegex(ValueError, "extrapolation is disabled"):
            model(torch.tensor(1.1), torch.zeros(2, 4))


if __name__ == "__main__":
    unittest.main()
