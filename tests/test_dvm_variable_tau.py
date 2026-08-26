from pathlib import Path
import sys
import unittest

import torch


SRC = Path(__file__).resolve().parents[1] / "dvm" / "src"
sys.path.insert(0, str(SRC))

from dvm_bgk_normal_shock_conservative import local_bgk_relaxation_time


class VariableTauTests(unittest.TestCase):
    def test_constant_tau_mode_is_exactly_one(self):
        rho = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        temperature = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64)
        tau = local_bgk_relaxation_time(rho, temperature)
        torch.testing.assert_close(tau, torch.ones_like(tau), rtol=0.0, atol=0.0)

    def test_hard_sphere_tau_is_mu_over_pressure(self):
        rho = torch.tensor([1.0, 3.0], dtype=torch.float64)
        temperature = torch.tensor([1.0, 11.0 / 3.0], dtype=torch.float64)
        tau = local_bgk_relaxation_time(
            rho,
            temperature,
            viscosity_exponent=0.5,
            rho_ref=1.0,
            temperature_ref=1.0,
        )
        expected = temperature.sqrt() / (rho * temperature)
        torch.testing.assert_close(tau, expected, rtol=1.0e-14, atol=0.0)
        torch.testing.assert_close(
            tau[0], torch.tensor(1.0, dtype=tau.dtype), rtol=0.0, atol=0.0
        )

    def test_reference_state_scaling_is_dimensionless(self):
        rho = torch.tensor([2.0], dtype=torch.float64)
        temperature = torch.tensor([4.0], dtype=torch.float64)
        tau = local_bgk_relaxation_time(
            rho,
            temperature,
            viscosity_exponent=0.5,
            rho_ref=2.0,
            temperature_ref=4.0,
        )
        torch.testing.assert_close(tau, torch.ones_like(tau), rtol=0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
