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


if __name__ == "__main__":
    unittest.main()
