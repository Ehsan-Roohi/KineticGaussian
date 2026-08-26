from __future__ import annotations

from typing import Dict, Sequence

import torch
from torch import nn


class ConditionalPhaseGaussianMixture(nn.Module):
    """Positive Gaussian mixture conditioned by global or local Mach bases.

    ``legendre`` reproduces the original global polynomial map. ``local_linear``
    uses compact, piecewise-linear hat functions over shared Mach anchors.  The
    latter is trained as one model, so kernel index ``m`` has the same identity
    at every anchor; this avoids the label-switching ambiguity that makes direct
    interpolation between independently fitted Gaussian mixtures ill-defined.
    """

    def __init__(
        self,
        num_kernels: int,
        variant: str = "xvx",
        mach_degree: int = 2,
        conditioning: str = "all",
        mach_basis: str = "legendre",
        mach_anchors: Sequence[float] | None = None,
        dim: int = 4,
        log_scale_min: float = -6.0,
        log_scale_max: float = -0.7,
        init_log_scale: float = -2.4,
        init_log_amp: float = -7.0,
    ) -> None:
        super().__init__()
        if dim != 4:
            raise ValueError("dim must be 4 for (x,vx,vy,vz)")
        if variant not in {"diag", "xvx"}:
            raise ValueError(f"Unknown conditional variant: {variant}")
        if conditioning not in {"all", "amplitude"}:
            raise ValueError(f"Unknown Mach conditioning mode: {conditioning}")
        if mach_basis not in {"legendre", "local_linear"}:
            raise ValueError(f"Unknown Mach basis: {mach_basis}")
        if mach_degree < 0 or mach_degree > 5:
            raise ValueError("mach_degree must be between 0 and 5")
        self.num_kernels = int(num_kernels)
        self.variant = variant
        self.mach_degree = int(mach_degree)
        self.conditioning = conditioning
        self.mach_basis = mach_basis
        self.dim = int(dim)
        self.log_scale_min = float(log_scale_min)
        self.log_scale_max = float(log_scale_max)

        if mach_basis == "local_linear":
            if mach_anchors is None or len(mach_anchors) < 2:
                raise ValueError("local_linear requires at least two normalized Mach anchors")
            anchors = torch.as_tensor(mach_anchors, dtype=torch.float32)
            if not bool(torch.all(anchors[1:] > anchors[:-1])):
                raise ValueError("mach_anchors must be strictly increasing")
            if float(anchors[0]) < -1.000001 or float(anchors[-1]) > 1.000001:
                raise ValueError("normalized mach_anchors must lie in [-1,1]")
            self.register_buffer("mach_anchors", anchors)
            terms = int(anchors.numel())
        else:
            self.register_buffer("mach_anchors", torch.empty(0, dtype=torch.float32))
            terms = self.mach_degree + 1
        geometry_terms = terms if self.conditioning == "all" else 1

        center0 = 0.2 * torch.randn(self.num_kernels, self.dim)
        center = center0.unsqueeze(0).repeat(geometry_terms, 1, 1)
        if mach_basis == "legendre" and geometry_terms > 1:
            center[1:].zero_()
        self.center_coeff = nn.Parameter(center)

        scale0 = self._inverse_bound(torch.full((self.num_kernels, self.dim), float(init_log_scale)))
        scale0 += 0.05 * torch.randn(self.num_kernels, self.dim)
        scale = scale0.unsqueeze(0).repeat(geometry_terms, 1, 1)
        if mach_basis == "legendre" and geometry_terms > 1:
            scale[1:].zero_()
        self.scale_coeff = nn.Parameter(scale)

        amp0 = float(init_log_amp) + 0.1 * torch.randn(self.num_kernels)
        amp = amp0.unsqueeze(0).repeat(terms, 1)
        if mach_basis == "legendre" and terms > 1:
            amp[1:].zero_()
        self.log_amp_coeff = nn.Parameter(amp)

        if self.variant == "xvx":
            self.corr_coeff = nn.Parameter(torch.zeros(geometry_terms, self.num_kernels))
        else:
            self.register_parameter("corr_coeff", None)

    def _inverse_bound(self, value: torch.Tensor) -> torch.Tensor:
        lo, hi = self.log_scale_min, self.log_scale_max
        y = ((value - lo) / (hi - lo)).clamp(1.0e-4, 1.0 - 1.0e-4)
        return torch.log(y / (1.0 - y))

    def mach_features(self, mach: torch.Tensor) -> torch.Tensor:
        m = mach.reshape(-1)
        if self.mach_basis == "local_linear":
            anchors = self.mach_anchors.to(device=m.device, dtype=m.dtype)
            tol = 32.0 * torch.finfo(m.dtype).eps
            if bool(torch.any(m < anchors[0] - tol)) or bool(torch.any(m > anchors[-1] + tol)):
                raise ValueError(
                    f"Mach coordinate outside local basis [{float(anchors[0]):.6g}, "
                    f"{float(anchors[-1]):.6g}]; extrapolation is disabled"
                )
            m = m.clamp(anchors[0], anchors[-1])
            hi = torch.bucketize(m.contiguous(), anchors).clamp(1, anchors.numel() - 1)
            lo = hi - 1
            a0, a1 = anchors[lo], anchors[hi]
            t = (m - a0) / (a1 - a0)
            phi = torch.zeros((m.numel(), anchors.numel()), dtype=m.dtype, device=m.device)
            phi.scatter_(1, lo[:, None], (1.0 - t)[:, None])
            phi.scatter_add_(1, hi[:, None], t[:, None])
            return phi

        values = [torch.ones_like(m)]
        if self.mach_degree >= 1:
            values.append(m)
        if self.mach_degree >= 2:
            values.append(0.5 * (3.0 * m * m - 1.0))
        for degree in range(3, self.mach_degree + 1):
            pn = ((2 * degree - 1) * m * values[-1] - (degree - 1) * values[-2]) / degree
            values.append(pn)
        return torch.stack(values, dim=1)

    def _conditioned(self, mach: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        phi = self.mach_features(mach)
        geometry_phi = phi[:, : self.center_coeff.shape[0]]
        centers_raw = torch.einsum("bt,tnd->bnd", geometry_phi, self.center_coeff)
        scale_raw = torch.einsum("bt,tnd->bnd", geometry_phi, self.scale_coeff)
        log_amp = torch.einsum("bt,tn->bn", phi, self.log_amp_coeff)
        centers = 1.15 * torch.tanh(centers_raw)
        log_scales = self.log_scale_min + (self.log_scale_max - self.log_scale_min) * torch.sigmoid(scale_raw)
        scales = torch.exp(log_scales)
        corr = None
        if self.corr_coeff is not None:
            corr_phi = phi[:, : self.corr_coeff.shape[0]]
            corr = 0.95 * torch.tanh(torch.einsum("bt,tn->bn", corr_phi, self.corr_coeff))
        return centers, scales, log_amp, corr

    def forward(self, mach: torch.Tensor | float, z: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(mach):
            mach = torch.tensor(float(mach), dtype=z.dtype, device=z.device)
        mach = mach.to(device=z.device, dtype=z.dtype).reshape(-1)
        if mach.numel() not in (1, z.shape[0]):
            raise ValueError(f"Mach input must have 1 or {z.shape[0]} entries, got {mach.numel()}")
        centers, scales, log_amp, corr = self._conditioned(mach)
        dz = z[:, None, :] - centers
        if self.variant == "diag":
            q = torch.sum((dz / (scales + 1.0e-20)) ** 2, dim=-1)
        else:
            a = dz[:, :, 0] / (scales[:, :, 0] + 1.0e-20)
            b = dz[:, :, 1] / (scales[:, :, 1] + 1.0e-20)
            denom = 1.0 - corr * corr + 1.0e-6
            q_xvx = (a * a - 2.0 * corr * a * b + b * b) / denom
            q_yz = (dz[:, :, 2] / (scales[:, :, 2] + 1.0e-20)) ** 2
            q_yz += (dz[:, :, 3] / (scales[:, :, 3] + 1.0e-20)) ** 2
            q = q_xvx + q_yz
        return torch.logsumexp(log_amp - 0.5 * q, dim=1)

    @torch.no_grad()
    def initialize_centers_from_samples(self, z_samples: torch.Tensor) -> None:
        if z_samples.ndim != 2 or z_samples.shape[1] != self.dim:
            raise ValueError(f"Expected samples with shape (M,{self.dim})")
        count = z_samples.shape[0]
        idx = (torch.randint(0, count, (self.num_kernels,), device=z_samples.device)
               if count < self.num_kernels else torch.randperm(count, device=z_samples.device)[:self.num_kernels])
        centers = (z_samples[idx].clamp(-1.10, 1.10) / 1.15).clamp(-0.999, 0.999)
        raw = torch.atanh(centers).to(self.center_coeff.device)
        if self.mach_basis == "local_linear":
            self.center_coeff.copy_(raw.unsqueeze(0).expand_as(self.center_coeff))
        else:
            self.center_coeff[0].copy_(raw)
            if self.center_coeff.shape[0] > 1:
                self.center_coeff[1:].zero_()

    def conditioning_regularization(self) -> torch.Tensor:
        """Adjacent-anchor smoothness that stabilizes shared kernel identities."""
        if self.mach_basis != "local_linear":
            return self.center_coeff.new_zeros(())
        penalties = []
        for tensor in (self.center_coeff, self.scale_coeff, self.log_amp_coeff, self.corr_coeff):
            if tensor is not None and tensor.shape[0] > 1:
                penalties.append(torch.mean((tensor[1:] - tensor[:-1]) ** 2))
        return torch.stack(penalties).mean() if penalties else self.center_coeff.new_zeros(())

    def parameter_count(self) -> int:
        return int(sum(item.numel() for item in self.parameters()))

    def metadata(self) -> Dict[str, object]:
        return {
            "model_class": self.__class__.__name__, "variant": self.variant,
            "conditioning": self.conditioning, "mach_basis": self.mach_basis,
            "mach_anchors_normalized": self.mach_anchors.detach().cpu().tolist(),
            "num_kernels": self.num_kernels, "mach_degree": self.mach_degree,
            "parameter_count": self.parameter_count(), "log_scale_min": self.log_scale_min,
            "log_scale_max": self.log_scale_max,
        }


def optimizer_for_conditional_model(model: ConditionalPhaseGaussianMixture, cfg: dict) -> torch.optim.Optimizer:
    lr = float(cfg.get("lr", 5.0e-4))
    groups = [
        {"params": [model.center_coeff], "lr": lr * float(cfg.get("center_lr_mult", 0.5))},
        {"params": [model.scale_coeff], "lr": lr * float(cfg.get("scale_lr_mult", 0.25))},
        {"params": [model.log_amp_coeff], "lr": lr * float(cfg.get("amp_lr_mult", 1.0))},
    ]
    if model.corr_coeff is not None:
        groups.append({"params": [model.corr_coeff], "lr": lr * float(cfg.get("corr_lr_mult", 0.2))})
    return torch.optim.AdamW(groups, lr=lr, weight_decay=float(cfg.get("weight_decay", 0.0)))
