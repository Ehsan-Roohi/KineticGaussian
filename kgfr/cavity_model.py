from __future__ import annotations

import torch
from torch import nn


class SharedSupportCavityGaussian(nn.Module):
    """Partition-of-unity Gaussian map used for the 20 cavity fields.

    The parameter count is ``N * (2 centers + 2 widths + C amplitudes) + C``.
    For the paper's C=20 this is exactly ``24*N + 20``.
    """

    def __init__(
        self,
        num_kernels: int,
        num_fields: int = 20,
        init_log_scale: float = -2.35,
        seed: int = 1234,
    ) -> None:
        super().__init__()
        if num_kernels < 1 or num_fields < 1:
            raise ValueError("num_kernels and num_fields must be positive")
        generator = torch.Generator().manual_seed(seed)
        self.num_kernels = int(num_kernels)
        self.num_fields = int(num_fields)
        self.centers = nn.Parameter(torch.rand(self.num_kernels, 2, generator=generator))
        self.log_scales = nn.Parameter(torch.full((self.num_kernels, 2), float(init_log_scale)))
        self.amplitudes = nn.Parameter(
            1.0e-2 * torch.randn(self.num_kernels, self.num_fields, generator=generator)
        )
        self.bias = nn.Parameter(torch.zeros(self.num_fields))

    def weights(self, xy: torch.Tensor) -> torch.Tensor:
        if xy.ndim != 2 or xy.shape[-1] != 2:
            raise ValueError("xy must have shape (batch,2)")
        scales = torch.exp(self.log_scales).clamp_min(1.0e-6)
        displacement = (xy[:, None, :] - self.centers[None, :, :]) / scales[None, :, :]
        logits = -torch.sum(displacement.square(), dim=-1)
        return torch.softmax(logits, dim=-1)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        return self.bias + self.weights(xy) @ self.amplitudes

    @property
    def parameter_count_formula(self) -> int:
        return self.num_kernels * (4 + self.num_fields) + self.num_fields

    def reset_centers(self, lower: torch.Tensor, upper: torch.Tensor, seed: int) -> None:
        if lower.shape != (2,) or upper.shape != (2,):
            raise ValueError("lower and upper must each have shape (2,)")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        unit = torch.rand(self.num_kernels, 2, generator=generator)
        initialized = lower.detach().cpu() + unit * (upper.detach().cpu() - lower.detach().cpu())
        with torch.no_grad():
            self.centers.copy_(initialized.to(self.centers))


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
