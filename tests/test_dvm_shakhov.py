from pathlib import Path
import math
import sys
import unittest

import torch


SRC = Path(__file__).resolve().parents[1] / "dvm" / "src"
sys.path.insert(0, str(SRC))

from dvm_bgk_normal_shock_conservative import (
    conservative_discrete_maxwellian,
    conservative_shakhov_heat_mode,
    exact_shakhov_relaxation,
    make_vgrid,
    moments,
    positive_conservative_moment_reprojection,
    state_maxwellian,
)


class ConservativeShakhovTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dtype = torch.float64
        cls.v, cls.v2, cls.w = make_vgrid(
            31, 19, 19, 9.0, torch.device("cpu"), cls.dtype
        )
        left = state_maxwellian(cls.v, cls.v2, cls.w, 0.72, 2.1, 0.85)
        right = state_maxwellian(cls.v, cls.v2, cls.w, 0.28, 0.2, 2.2)
        cls.f = (left + right)[None, :]
        cls.rho, cls.ux, cls.T, cls.qx, _ = moments(
            cls.f, cls.v, cls.v2, cls.w
        )
        cls.M = conservative_discrete_maxwellian(
            cls.v, cls.v2, cls.w, cls.rho, cls.ux, cls.T, niter=8
        )
        cls.M_rho, cls.M_ux, cls.M_T, cls.M_qx, _ = moments(
            cls.M, cls.v, cls.v2, cls.w
        )
        cls.qx_nonequilibrium = cls.qx - cls.M_qx
        cls.heat_mode = conservative_shakhov_heat_mode(
            cls.v,
            cls.v2,
            cls.w,
            cls.M,
            cls.ux,
            cls.T,
            cls.qx_nonequilibrium,
        )

    def test_heat_mode_preserves_collision_invariants(self):
        h = self.heat_mode[0]
        invariant_moments = torch.stack(
            (
                torch.sum(h * self.w),
                torch.sum(h * self.v[:, 0] * self.w),
                torch.sum(h * self.v[:, 1] * self.w),
                torch.sum(h * self.v[:, 2] * self.w),
                torch.sum(h * self.v2 * self.w),
            )
        )
        torch.testing.assert_close(
            invariant_moments,
            torch.zeros_like(invariant_moments),
            rtol=0.0,
            atol=2.0e-11,
        )

    def test_heat_mode_has_exact_discrete_heat_flux(self):
        _, _, _, recovered_total_qx, _ = moments(
            self.M + self.heat_mode, self.v, self.v2, self.w
        )
        recovered_mode_qx = recovered_total_qx - self.M_qx
        torch.testing.assert_close(
            recovered_mode_qx,
            self.qx_nonequilibrium,
            rtol=2.0e-11,
            atol=2.0e-12,
        )

    def test_shakhov_target_heat_flux_is_one_minus_pr(self):
        prandtl = 2.0 / 3.0
        target = self.M + (1.0 - prandtl) * self.heat_mode
        _, _, _, target_total_qx, _ = moments(target, self.v, self.v2, self.w)
        target_mode_qx = target_total_qx - self.M_qx
        torch.testing.assert_close(
            target_mode_qx,
            (1.0 - prandtl) * self.qx_nonequilibrium,
            rtol=2.0e-11,
            atol=2.0e-12,
        )

    def test_exact_collision_relaxes_heat_flux_at_prandtl_rate(self):
        prandtl = 2.0 / 3.0
        dt = 0.37
        tau = torch.tensor([1.41], dtype=self.dtype)
        updated = exact_shakhov_relaxation(
            self.f, self.M, self.heat_mode, tau, dt, prandtl
        )
        rho, ux, temperature, updated_qx, _ = moments(
            updated, self.v, self.v2, self.w
        )
        expected_qx = self.M_qx + self.qx_nonequilibrium * math.exp(
            -prandtl * dt / float(tau[0])
        )
        torch.testing.assert_close(updated_qx, expected_qx, rtol=3.0e-11, atol=3.0e-12)
        torch.testing.assert_close(rho, self.rho, rtol=2.0e-11, atol=2.0e-12)
        torch.testing.assert_close(ux, self.ux, rtol=2.0e-11, atol=2.0e-12)
        torch.testing.assert_close(temperature, self.T, rtol=2.0e-11, atol=2.0e-12)

    def test_prandtl_one_reduces_to_bgk_relaxation(self):
        dt = 0.19
        tau = torch.tensor([0.83], dtype=self.dtype)
        updated = exact_shakhov_relaxation(
            self.f, self.M, self.heat_mode, tau, dt, prandtl=1.0
        )
        expected = self.M + (self.f - self.M) * torch.exp(-dt / tau)[:, None]
        torch.testing.assert_close(updated, expected, rtol=0.0, atol=0.0)

    def test_positive_reprojection_is_identity_when_no_flooring_is_needed(self):
        repaired, diagnostics = positive_conservative_moment_reprojection(
            self.f,
            self.v,
            self.v2,
            self.w,
            self.rho,
            self.ux,
            self.T,
        )
        torch.testing.assert_close(repaired, self.f, rtol=0.0, atol=0.0)
        self.assertEqual(int(diagnostics["negative_entry_count"]), 0)
        self.assertEqual(int(diagnostics["floor_repair_entry_count"]), 0)
        self.assertEqual(int(diagnostics["repaired_cell_count"]), 0)

    def test_positive_reprojection_restores_invariants_after_tail_flooring(self):
        # Production violations, if any, occur in exponentially small tails.
        # Exercise that regime instead of asking the local Newton repair to
        # recover an arbitrarily large, globally non-positive Shakhov target.
        candidate = (self.M + 0.01 * self.heat_mode).clone()
        self.assertGreater(float(torch.min(candidate)), 0.0)
        tail_index = int(torch.argmin(candidate[0]))
        candidate[0, tail_index] = -candidate[0, tail_index]
        self.assertLess(float(torch.min(candidate)), 0.0)

        repaired, diagnostics = positive_conservative_moment_reprojection(
            candidate,
            self.v,
            self.v2,
            self.w,
            self.M_rho,
            self.M_ux,
            self.M_T,
            newton_iterations=8,
        )
        rho, ux, temperature, _, _ = moments(
            repaired, self.v, self.v2, self.w
        )
        self.assertGreater(float(torch.min(repaired)), 0.0)
        self.assertGreater(int(diagnostics["negative_entry_count"]), 0)
        self.assertGreater(int(diagnostics["repaired_cell_count"]), 0)
        torch.testing.assert_close(rho, self.M_rho, rtol=2.0e-10, atol=2.0e-12)
        torch.testing.assert_close(ux, self.M_ux, rtol=2.0e-10, atol=2.0e-12)
        torch.testing.assert_close(
            temperature, self.M_T, rtol=2.0e-10, atol=2.0e-12
        )
        self.assertLess(
            float(
                diagnostics[
                    "maximum_post_repair_invariant_relative_error"
                ]
            ),
            2.0e-10,
        )


if __name__ == "__main__":
    unittest.main()
