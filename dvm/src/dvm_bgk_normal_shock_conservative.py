#!/usr/bin/env python
import argparse
import math
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def normal_shock_states(M1=2.0, gamma=5.0/3.0, rho1=1.0, T1=1.0):
    a1 = math.sqrt(gamma*T1)
    u1 = M1*a1

    r = ((gamma+1.0)*M1*M1)/((gamma-1.0)*M1*M1 + 2.0)
    p2_p1 = 1.0 + 2.0*gamma/(gamma+1.0)*(M1*M1 - 1.0)

    rho2 = rho1*r
    T2 = T1*p2_p1/r
    u2 = u1/r

    return {
        "rho1": rho1, "u1": u1, "T1": T1,
        "rho2": rho2, "u2": u2, "T2": T2,
        "gamma": gamma, "M1": M1
    }


def make_vgrid(
    nvx,
    nvy,
    nvz,
    vmax,
    device,
    dtype,
    axis_nodes=None,
    axis_weights=None,
):
    """Construct a tensor velocity quadrature.

    ``axis_nodes``/``axis_weights`` allow the high-Mach solver to use the
    certified composite Gauss--Legendre grid.  Omitting them preserves the
    original uniform-cube behavior and checkpoint reproducibility.
    """
    if axis_nodes is None:
        vx = torch.linspace(-vmax, vmax, nvx, device=device, dtype=dtype)
        vy = torch.linspace(-vmax, vmax, nvy, device=device, dtype=dtype)
        vz = torch.linspace(-vmax, vmax, nvz, device=device, dtype=dtype)
    else:
        if axis_weights is None or len(axis_nodes) != 3 or len(axis_weights) != 3:
            raise ValueError("axis_nodes and axis_weights must each contain three arrays")
        vx, vy, vz = [torch.as_tensor(values, device=device, dtype=dtype) for values in axis_nodes]

    def trap_w(n, h):
        w = torch.ones(n, device=device, dtype=dtype)*h
        w[0] *= 0.5
        w[-1] *= 0.5
        return w

    if axis_nodes is None:
        wx = trap_w(nvx, 2*vmax/(nvx-1))
        wy = trap_w(nvy, 2*vmax/(nvy-1))
        wz = trap_w(nvz, 2*vmax/(nvz-1))
    else:
        wx, wy, wz = [torch.as_tensor(values, device=device, dtype=dtype) for values in axis_weights]

    VX, VY, VZ = torch.meshgrid(vx, vy, vz, indexing="ij")
    W = wx[:, None, None]*wy[None, :, None]*wz[None, None, :]

    v = torch.stack([VX.reshape(-1), VY.reshape(-1), VZ.reshape(-1)], dim=1)
    w = W.reshape(-1)
    v2 = v[:,0]**2 + v[:,1]**2 + v[:,2]**2
    return v, v2, w


def moments(f, v, v2, w):
    rho = torch.sum(f*w[None, :], dim=1)
    momx = torch.sum(f*v[None, :, 0]*w[None, :], dim=1)
    ux = momx/(rho + 1.0e-30)

    e2 = torch.sum(f*v2[None, :]*w[None, :], dim=1)
    T = (e2/(rho + 1.0e-30) - ux**2)/3.0
    T = torch.clamp(T, min=1.0e-10)

    cx = v[None, :, 0] - ux[:, None]
    cy = v[None, :, 1]
    cz = v[None, :, 2]
    c2 = cx**2 + cy**2 + cz**2

    qx = 0.5*torch.sum(c2*cx*f*w[None, :], dim=1)
    sig = torch.sum((cx**2 - c2/3.0)*f*w[None, :], dim=1)

    return rho, ux, T, qx, sig


def moments_chunked(f, v, v2, w, x_chunk=64):
    """Evaluate moments without materializing full ``Nx x Nv`` temporaries."""
    nx = f.shape[0]
    outputs = [torch.empty(nx, device=f.device, dtype=f.dtype) for _ in range(5)]
    for i0 in range(0, nx, x_chunk):
        i1 = min(nx, i0 + x_chunk)
        values = moments(f[i0:i1], v, v2, w)
        for target, value in zip(outputs, values):
            target[i0:i1] = value
    return tuple(outputs)


def conservative_discrete_maxwellian(v, v2, w, rho_target, u_target, T_target, niter=5):
    """
    Construct a discrete Maxwellian on the given velocity grid whose quadrature
    moments match rho_target, u_target, and T_target.

    Unknown parameters are u_p and T_p in the Maxwellian exponent. Density is
    then scaled linearly to match rho. Newton iterations solve the discrete mean
    and temperature constraints.
    """
    device = v.device
    dtype = v.dtype
    rho_target = rho_target.to(device=device, dtype=dtype)
    u_target = u_target.to(device=device, dtype=dtype)
    T_target = torch.clamp(T_target.to(device=device, dtype=dtype), min=1.0e-8)

    u = u_target.clone()
    logT = torch.log(T_target.clone())

    vx = v[:, 0]
    two_pi = torch.tensor(2.0*math.pi, device=device, dtype=dtype)

    for _ in range(niter):
        T = torch.exp(logT)
        cx = vx[None, :] - u[:, None]
        c2 = cx**2 + v[None, :, 1]**2 + v[None, :, 2]**2

        logM0 = -1.5*torch.log(two_pi*T[:, None]) - c2/(2.0*T[:, None])
        M0 = torch.exp(logM0)

        Z0 = torch.sum(M0*w[None, :], dim=1)
        Z1 = torch.sum(M0*vx[None, :]*w[None, :], dim=1)
        Z2 = torch.sum(M0*v2[None, :]*w[None, :], dim=1)

        mean = Z1/(Z0 + 1.0e-30)
        temp = (Z2/(Z0 + 1.0e-30) - mean**2)/3.0

        r1 = mean - u_target
        r2 = temp - T_target

        dlog_du = cx/T[:, None]
        dlog_dL = -1.5 + c2/(2.0*T[:, None])  # L = log(T)

        dZ0u = torch.sum(M0*dlog_du*w[None, :], dim=1)
        dZ1u = torch.sum(M0*vx[None, :]*dlog_du*w[None, :], dim=1)
        dZ2u = torch.sum(M0*v2[None, :]*dlog_du*w[None, :], dim=1)

        dZ0L = torch.sum(M0*dlog_dL*w[None, :], dim=1)
        dZ1L = torch.sum(M0*vx[None, :]*dlog_dL*w[None, :], dim=1)
        dZ2L = torch.sum(M0*v2[None, :]*dlog_dL*w[None, :], dim=1)

        invZ0 = 1.0/(Z0 + 1.0e-30)

        dmean_du = dZ1u*invZ0 - mean*dZ0u*invZ0
        dmean_L  = dZ1L*invZ0 - mean*dZ0L*invZ0

        dE_du = dZ2u*invZ0 - (Z2*invZ0)*dZ0u*invZ0
        dE_L  = dZ2L*invZ0 - (Z2*invZ0)*dZ0L*invZ0

        dtemp_du = (dE_du - 2.0*mean*dmean_du)/3.0
        dtemp_L  = (dE_L  - 2.0*mean*dmean_L)/3.0

        # Solve J delta = -r, where variables are [u, logT].
        a = dmean_du
        b = dmean_L
        c = dtemp_du
        d = dtemp_L
        det = a*d - b*c
        det = torch.where(torch.abs(det) < 1.0e-14, torch.sign(det + 1.0e-30)*1.0e-14, det)

        du = (-r1*d + b*r2)/det
        dL = (c*r1 - a*r2)/det

        du = torch.clamp(du, -0.25, 0.25)
        dL = torch.clamp(dL, -0.25, 0.25)

        u = u + du
        logT = logT + dL

    T = torch.exp(logT)
    cx = vx[None, :] - u[:, None]
    c2 = cx**2 + v[None, :, 1]**2 + v[None, :, 2]**2

    logM0 = -1.5*torch.log(two_pi*T[:, None]) - c2/(2.0*T[:, None])
    M0 = torch.exp(logM0)
    Z0 = torch.sum(M0*w[None, :], dim=1)

    scale = rho_target/(Z0 + 1.0e-30)
    M = scale[:, None]*M0
    return torch.clamp(M, min=1.0e-30)


def conservative_discrete_maxwellian_chunked(
    v,
    v2,
    w,
    rho_target,
    u_target,
    T_target,
    niter=5,
    x_chunk=64,
):
    """Construct local discrete Maxwellians with bounded accelerator memory."""
    nx = rho_target.numel()
    result = torch.empty((nx, v.shape[0]), device=v.device, dtype=v.dtype)
    for i0 in range(0, nx, x_chunk):
        i1 = min(nx, i0 + x_chunk)
        result[i0:i1] = conservative_discrete_maxwellian(
            v,
            v2,
            w,
            rho_target[i0:i1],
            u_target[i0:i1],
            T_target[i0:i1],
            niter=niter,
        )
    return result


def local_bgk_relaxation_time(
    rho,
    temperature,
    viscosity_exponent=None,
    rho_ref=1.0,
    temperature_ref=1.0,
):
    """Return the nondimensional local BGK relaxation time.

    The upstream relaxation time is the time unit.  For

        mu / mu_ref = (T / T_ref)**phi,     tau = mu / p,

    the nondimensional relaxation time is

        tau / tau_ref = (T / T_ref)**phi * p_ref / p.

    ``viscosity_exponent=None`` preserves the historical constant-tau solver.
    """
    if viscosity_exponent is None:
        return torch.ones_like(temperature)
    if viscosity_exponent < 0.0:
        raise ValueError("viscosity_exponent must be nonnegative")
    if rho_ref <= 0.0 or temperature_ref <= 0.0:
        raise ValueError("reference density and temperature must be positive")

    pressure = torch.clamp(rho * temperature, min=1.0e-30)
    pressure_ref = rho_ref * temperature_ref
    temperature_ratio = torch.clamp(temperature / temperature_ref, min=1.0e-30)
    tau = temperature_ratio.pow(viscosity_exponent) * pressure_ref / pressure
    return torch.clamp(tau, min=1.0e-12)


def conservative_shakhov_heat_mode(
    v,
    v2,
    w,
    local_maxwellian,
    ux,
    temperature,
    qx,
):
    """Return the discrete Shakhov heat-flux mode with exact moments.

    The continuum Shakhov correction is proportional to

        M (q_x c_x)/(5 p T) (c^2/T - 5).

    On a finite velocity grid this polynomial can acquire small collision-
    invariant moments.  We project those residuals out in the span
    ``[1, v_x, |v|^2]`` (the transverse components vanish by quadrature
    symmetry), then rescale the mode so its discrete heat flux equals the
    supplied nonequilibrium ``qx`` exactly.  Consequently, adding
    ``(1-Pr) * heat_mode`` to
    the conservative discrete Maxwellian preserves mass, momentum, and energy
    while giving the Shakhov target heat flux ``(1-Pr) qx``.
    """
    if local_maxwellian.ndim != 2:
        raise ValueError("local_maxwellian must have shape (nx, nv)")
    if local_maxwellian.shape[1] != v.shape[0]:
        raise ValueError("velocity dimension does not match local_maxwellian")

    ux = ux.to(device=v.device, dtype=v.dtype)
    temperature = torch.clamp(
        temperature.to(device=v.device, dtype=v.dtype), min=1.0e-10
    )
    qx = qx.to(device=v.device, dtype=v.dtype)

    cx = v[None, :, 0] - ux[:, None]
    c2 = cx**2 + v[None, :, 1]**2 + v[None, :, 2]**2
    pressure = torch.sum(local_maxwellian * w[None, :], dim=1) * temperature
    raw = local_maxwellian * (
        qx[:, None]
        * cx
        * (c2 / temperature[:, None] - 5.0)
        / torch.clamp(5.0 * pressure * temperature, min=1.0e-30)[:, None]
    )

    # Only [1, vx, |v|^2] can have nonzero residuals for this 1-D symmetric
    # quadrature.  Projecting three rather than five invariants avoids needless
    # accelerator work while retaining full mass/momentum/energy conservation.
    psi = torch.stack((torch.ones_like(v2), v[:, 0], v2), dim=0)
    weighted_maxwellian = local_maxwellian * w[None, :]
    gram = torch.einsum("iv,av,bv->iab", weighted_maxwellian, psi, psi)
    residual = torch.einsum("iv,av,v->ia", raw, psi, w)
    coefficients = torch.linalg.solve(gram, residual.unsqueeze(-1)).squeeze(-1)
    projected = raw - local_maxwellian * torch.einsum(
        "ia,av->iv", coefficients, psi
    )

    projected_qx = 0.5 * torch.sum(
        projected * c2 * cx * w[None, :], dim=1
    )
    thermal_scale = torch.clamp(pressure * torch.sqrt(temperature), min=1.0e-30)
    small = torch.abs(qx) <= 100.0 * torch.finfo(v.dtype).eps * thermal_scale
    safe_projected_qx = torch.where(
        torch.abs(projected_qx) > 100.0 * torch.finfo(v.dtype).eps * thermal_scale,
        projected_qx,
        torch.ones_like(projected_qx),
    )
    scale = torch.where(small, torch.zeros_like(qx), qx / safe_projected_qx)
    heat_mode = projected * scale[:, None]
    return heat_mode


def exact_shakhov_relaxation(
    fstar,
    local_maxwellian,
    heat_mode,
    tau,
    dt,
    prandtl,
):
    """Integrate the homogeneous Shakhov collision term exactly for one step."""
    if prandtl <= 0.0:
        raise ValueError("prandtl must be positive")
    bgk_decay = torch.exp(-dt / tau)[:, None]
    heat_decay = torch.exp(-prandtl * dt / tau)[:, None]
    return (
        local_maxwellian
        + (fstar - local_maxwellian) * bgk_decay
        + heat_mode * (heat_decay - bgk_decay)
    )


def positive_conservative_moment_reprojection(
    candidate,
    v,
    v2,
    w,
    rho_target,
    ux_target,
    temperature_target,
    floor=None,
    newton_iterations=8,
    maximum_exponent_step=0.5,
):
    """Repair non-positive Shakhov values while preserving ``rho,u,T,qx``.

    A Shakhov update is not a convex combination and can therefore place a
    subset of velocity nodes below the numerical floor.  A plain ``clamp``
    silently changes mass, momentum, energy, and the heat flux that carries the
    Prandtl correction.  Here only affected spatial cells are floored and then
    exponentially tilted in a locally scaled four-moment basis,

        f_repaired = max(f_candidate, floor)
                     exp(a + b eta_x + c eta^2 + d eta^2 eta_x / 2),

    where ``eta_x=(v_x-u_x)/sqrt(T)`` and ``eta^2=|v-u|^2/T``.  The four
    constraints are equivalent to discrete mass, x-momentum, energy, and heat
    flux.  The exponential form remains strictly positive.  Cells that do not
    require flooring are returned bit-for-bit unchanged.

    The returned diagnostics are accelerator tensors so a production caller
    can accumulate them without synchronizing after every spatial chunk.
    """
    if candidate.ndim != 2:
        raise ValueError("candidate must have shape (nx, nv)")
    if candidate.shape[1] != v.shape[0]:
        raise ValueError("velocity dimension does not match candidate")
    if floor is None:
        floor = torch.finfo(candidate.dtype).tiny
    if floor <= 0.0:
        raise ValueError("floor must be positive")
    if newton_iterations < 1:
        raise ValueError("newton_iterations must be positive")
    if maximum_exponent_step <= 0.0:
        raise ValueError("maximum_exponent_step must be positive")

    rho_target = rho_target.to(device=v.device, dtype=v.dtype)
    ux_target = ux_target.to(device=v.device, dtype=v.dtype)
    temperature_target = torch.clamp(
        temperature_target.to(device=v.device, dtype=v.dtype), min=1.0e-10
    )
    invariant_psi = torch.stack((torch.ones_like(v2), v[:, 0], v2), dim=0)
    invariant_target = torch.stack(
        (
            rho_target,
            rho_target * ux_target,
            rho_target * (ux_target**2 + 3.0 * temperature_target),
        ),
        dim=1,
    )

    floor_mask = candidate < floor
    repair_cells = torch.any(floor_mask, dim=1)
    selected = torch.clamp(candidate[repair_cells], min=floor)
    selected_rho = rho_target[repair_cells]
    selected_ux = ux_target[repair_cells]
    selected_temperature = temperature_target[repair_cells]
    tiny = torch.finfo(v.dtype).tiny

    thermal_speed = torch.sqrt(selected_temperature)
    cx = v[None, :, 0] - selected_ux[:, None]
    c2 = cx**2 + v[None, :, 1] ** 2 + v[None, :, 2] ** 2
    eta_x = cx / thermal_speed[:, None]
    eta2 = c2 / selected_temperature[:, None]
    heat_basis = 0.5 * eta2 * eta_x
    ones = torch.ones_like(eta_x)
    basis = torch.stack((ones, eta_x, eta2, heat_basis), dim=1)

    q_candidate = 0.5 * torch.sum(
        candidate[repair_cells] * c2 * cx * w[None, :], dim=1
    )
    heat_scale = torch.clamp(
        selected_rho * selected_temperature**1.5, min=tiny
    )
    selected_target = torch.stack(
        (
            selected_rho,
            torch.zeros_like(selected_rho),
            3.0 * selected_rho,
            q_candidate / selected_temperature**1.5,
        ),
        dim=1,
    )

    def scaled_moments(distribution):
        return torch.einsum("iv,iav,v->ia", distribution, basis, w)

    for _ in range(newton_iterations):
        weighted = selected * w[None, :]
        current = torch.einsum("iv,iav->ia", weighted, basis)
        residual = current - selected_target
        gram = torch.einsum("iv,iav,ibv->iab", weighted, basis, basis)
        coefficients = torch.linalg.solve(
            gram, residual.unsqueeze(-1)
        ).squeeze(-1)
        exponent_step = -torch.einsum("ia,iav->iv", coefficients, basis)
        largest_step = torch.amax(torch.abs(exponent_step), dim=1)
        step_scale = torch.clamp(
            maximum_exponent_step
            / torch.clamp(largest_step, min=torch.finfo(v.dtype).tiny),
            max=1.0,
        )
        selected = selected * torch.exp(exponent_step * step_scale[:, None])

    repaired = candidate.clone()
    repaired[repair_cells] = selected

    def invariant_moments(distribution):
        return torch.einsum(
            "iv,av,v->ia", distribution, invariant_psi, w
        )

    selected_invariant_target = invariant_target[repair_cells]
    pre_invariant_residual = (
        invariant_moments(torch.clamp(candidate[repair_cells], min=floor))
        - selected_invariant_target
    )
    post_invariant_residual = (
        invariant_moments(selected) - selected_invariant_target
    )
    invariant_scale = torch.stack(
        (
            rho_target,
            rho_target
            * (torch.abs(ux_target) + torch.sqrt(temperature_target)),
            rho_target * (ux_target**2 + 3.0 * temperature_target),
        ),
        dim=1,
    )[repair_cells]
    pre_relative = torch.abs(pre_invariant_residual) / torch.clamp(
        invariant_scale, min=tiny
    )
    post_relative = torch.abs(post_invariant_residual) / torch.clamp(
        invariant_scale, min=tiny
    )

    q_repaired = 0.5 * torch.sum(selected * c2 * cx * w[None, :], dim=1)
    heat_flux_change = torch.abs(q_repaired - q_candidate) / heat_scale
    post_scaled_residual = scaled_moments(selected) - selected_target
    scaled_constraint_scale = torch.stack(
        (
            selected_rho,
            selected_rho,
            3.0 * selected_rho,
            selected_rho,
        ),
        dim=1,
    )
    post_four_moment_relative = torch.abs(post_scaled_residual) / torch.clamp(
        scaled_constraint_scale, min=tiny
    )

    zero = candidate.new_zeros(1)
    diagnostics = {
        "candidate_entry_count": candidate.numel(),
        "collision_cell_count": candidate.shape[0],
        "negative_entry_count": torch.sum(candidate < 0.0),
        "floor_repair_entry_count": torch.sum(floor_mask),
        "repaired_cell_count": torch.sum(repair_cells),
        "minimum_unrepaired_value": torch.amin(candidate),
        "maximum_pre_repair_invariant_relative_error": torch.max(
            torch.cat((zero, pre_relative.reshape(-1)))
        ),
        "maximum_post_repair_invariant_relative_error": torch.max(
            torch.cat((zero, post_relative.reshape(-1)))
        ),
        "maximum_repair_heat_flux_relative_change": torch.max(
            torch.cat((zero, heat_flux_change.reshape(-1)))
        ),
        "maximum_post_repair_four_moment_relative_error": torch.max(
            torch.cat((zero, post_four_moment_relative.reshape(-1)))
        ),
    }
    return repaired, diagnostics


def advance_shakhov_chunked(
    f,
    ML,
    MR,
    v,
    v2,
    w,
    dx,
    dt,
    prandtl=2.0 / 3.0,
    corr_iters=4,
    x_chunk=64,
    viscosity_exponent=0.5,
    rho_ref=1.0,
    temperature_ref=1.0,
    positivity_diagnostics=None,
):
    """Advance one conservative upwind/Shakhov step.

    The local relaxation law is identical to the variable-tau BGK solver,

        tau/tau_ref = (T/T_ref)**phi * p_ref/p.

    Collision is integrated analytically by decomposing the nonequilibrium
    distribution into its Shakhov heat-flux mode and the remaining modes.  The
    former decays as ``exp(-Pr*dt/tau)`` and the latter as ``exp(-dt/tau)``.
    This avoids the frozen-target first-order approximation to the Prandtl
    correction.  ``Pr=1`` dispatches to the historical BGK path exactly.
    """
    if prandtl <= 0.0:
        raise ValueError("prandtl must be positive")
    if math.isclose(float(prandtl), 1.0, rel_tol=0.0, abs_tol=0.0):
        return advance_bgk_chunked(
            f,
            ML,
            MR,
            v,
            v2,
            w,
            dx,
            dt,
            corr_iters=corr_iters,
            x_chunk=x_chunk,
            viscosity_exponent=viscosity_exponent,
            rho_ref=rho_ref,
            temperature_ref=temperature_ref,
        )

    nx = f.shape[0]
    output = torch.empty_like(f)
    positive = v[:, 0] > 0
    negative = v[:, 0] < 0
    nonnegative = v[:, 0] >= 0
    for i0 in range(0, nx, x_chunk):
        i1 = min(nx, i0 + x_chunk)
        current = f[i0:i1]
        left_head = ML[None, :] if i0 == 0 else f[i0 - 1:i0]
        left = torch.cat([left_head, f[i0:i1 - 1]], dim=0)
        right_tail = MR[None, :] if i1 == nx else f[i1:i1 + 1]
        right = torch.cat([f[i0 + 1:i1], right_tail], dim=0)
        derivative = torch.where(
            nonnegative[None, :],
            (current - left) / dx,
            (right - current) / dx,
        )
        # The first-order upwind step is a convex combination under the stated
        # CFL condition.  Preserve its positive deep tail instead of repeatedly
        # lifting every value to the historical 1e-30 diagnostic floor.
        fstar = torch.clamp(
            current - dt * v[None, :, 0] * derivative,
            min=torch.finfo(f.dtype).tiny,
        )
        if i0 == 0:
            fstar[0, positive] = ML[positive]
        if i1 == nx:
            fstar[-1, negative] = MR[negative]

        rho, ux, temperature, qx_raw, _ = moments(fstar, v, v2, w)
        local_maxwellian = conservative_discrete_maxwellian(
            v, v2, w, rho, ux, temperature, niter=corr_iters
        )
        cx = v[None, :, 0] - ux[:, None]
        c2 = cx**2 + v[None, :, 1]**2 + v[None, :, 2]**2
        qx_equilibrium = 0.5 * torch.sum(
            local_maxwellian * c2 * cx * w[None, :], dim=1
        )
        qx_nonequilibrium = qx_raw - qx_equilibrium
        heat_mode = conservative_shakhov_heat_mode(
            v, v2, w, local_maxwellian, ux, temperature, qx_nonequilibrium
        )
        tau = local_bgk_relaxation_time(
            rho,
            temperature,
            viscosity_exponent=viscosity_exponent,
            rho_ref=rho_ref,
            temperature_ref=temperature_ref,
        )
        updated_unclipped = exact_shakhov_relaxation(
            fstar,
            local_maxwellian,
            heat_mode,
            tau,
            dt,
            prandtl,
        )
        updated, repair_diagnostics = positive_conservative_moment_reprojection(
            updated_unclipped,
            v,
            v2,
            w,
            rho,
            ux,
            temperature,
        )
        if positivity_diagnostics is not None:
            positivity_diagnostics["candidate_entry_count"] += repair_diagnostics[
                "candidate_entry_count"
            ]
            positivity_diagnostics["collision_cell_count"] += repair_diagnostics[
                "collision_cell_count"
            ]
            for key in (
                "negative_entry_count",
                "floor_repair_entry_count",
                "repaired_cell_count",
            ):
                positivity_diagnostics[key] += repair_diagnostics[key]
            positivity_diagnostics["minimum_unrepaired_value"] = torch.minimum(
                positivity_diagnostics["minimum_unrepaired_value"],
                repair_diagnostics["minimum_unrepaired_value"],
            )
            for key in (
                "maximum_pre_repair_invariant_relative_error",
                "maximum_post_repair_invariant_relative_error",
                "maximum_repair_heat_flux_relative_change",
                "maximum_post_repair_four_moment_relative_error",
            ):
                positivity_diagnostics[key] = torch.maximum(
                    positivity_diagnostics[key], repair_diagnostics[key]
                )
        if i0 == 0:
            updated[0, positive] = ML[positive]
        if i1 == nx:
            updated[-1, negative] = MR[negative]
        output[i0:i1] = updated
    return output


def advance_bgk_chunked(
    f,
    ML,
    MR,
    v,
    v2,
    w,
    dx,
    dt,
    corr_iters=4,
    x_chunk=64,
    viscosity_exponent=None,
    rho_ref=1.0,
    temperature_ref=1.0,
):
    """Advance one exact-relaxation upwind/BGK step.

    Peak accelerator memory is proportional to ``x_chunk``.  When a viscosity
    exponent is supplied, every spatial cell uses its local ``tau = mu/p``.
    """
    nx = f.shape[0]
    output = torch.empty_like(f)
    positive = v[:, 0] > 0
    negative = v[:, 0] < 0
    nonnegative = v[:, 0] >= 0
    for i0 in range(0, nx, x_chunk):
        i1 = min(nx, i0 + x_chunk)
        current = f[i0:i1]
        left_head = ML[None, :] if i0 == 0 else f[i0 - 1:i0]
        left = torch.cat([left_head, f[i0:i1 - 1]], dim=0)
        right_tail = MR[None, :] if i1 == nx else f[i1:i1 + 1]
        right = torch.cat([f[i0 + 1:i1], right_tail], dim=0)
        derivative = torch.where(
            nonnegative[None, :],
            (current - left) / dx,
            (right - current) / dx,
        )
        fstar = torch.clamp(current - dt * v[None, :, 0] * derivative, min=1.0e-30)
        if i0 == 0:
            fstar[0, positive] = ML[positive]
        if i1 == nx:
            fstar[-1, negative] = MR[negative]
        rho, ux, temperature, _, _ = moments(fstar, v, v2, w)
        local_maxwellian = conservative_discrete_maxwellian(
            v, v2, w, rho, ux, temperature, niter=corr_iters
        )
        if viscosity_exponent is None:
            # Preserve the historical default path exactly.
            relaxation = math.exp(-dt)
        else:
            tau = local_bgk_relaxation_time(
                rho,
                temperature,
                viscosity_exponent=viscosity_exponent,
                rho_ref=rho_ref,
                temperature_ref=temperature_ref,
            )
            relaxation = torch.exp(-dt / tau)[:, None]
        updated = torch.clamp(
            local_maxwellian + (fstar - local_maxwellian) * relaxation,
            min=1.0e-30,
        )
        if i0 == 0:
            updated[0, positive] = ML[positive]
        if i1 == nx:
            updated[-1, negative] = MR[negative]
        output[i0:i1] = updated
    return output


def state_maxwellian(v, v2, w, rho, u, T):
    rho_t = torch.tensor([rho], device=v.device, dtype=v.dtype)
    u_t = torch.tensor([u], device=v.device, dtype=v.dtype)
    T_t = torch.tensor([T], device=v.device, dtype=v.dtype)
    return conservative_discrete_maxwellian(v, v2, w, rho_t, u_t, T_t, niter=8)[0]


def find_crossing(x, rho, rho_mid):
    xr = x.detach().cpu().numpy()
    rr = rho.detach().cpu().numpy()
    y = rr - rho_mid
    idx = np.where(y[:-1]*y[1:] <= 0)[0]
    if len(idx) == 0:
        return 0.0
    k = idx[np.argmin(np.abs(xr[idx]))]
    x0, x1 = xr[k], xr[k+1]
    y0, y1 = y[k], y[k+1]
    if abs(y1-y0) < 1.0e-14:
        return float(x0)
    return float(x0 - y0*(x1-x0)/(y1-y0))


def recenter_f(f, x, shift, ML, MR):
    nx, nv = f.shape
    dx = x[1] - x[0]
    xp = x + shift
    s = (xp - x[0])/dx
    i0 = torch.floor(s).long()
    a = (s - i0.to(s.dtype)).clamp(0, 1)

    out = torch.empty_like(f)
    left = i0 < 0
    right = i0 >= nx-1
    mid = ~(left | right)

    if torch.any(mid):
        ii = i0[mid]
        aa = a[mid][:, None]
        out[mid] = (1-aa)*f[ii] + aa*f[ii+1]
    if torch.any(left):
        out[left] = ML[None, :]
    if torch.any(right):
        out[right] = MR[None, :]
    return out


def save_npz(path, x_scaled, x_mfp, rho, ux, T, qx, sig, states, xhalf_mfp):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        x=x_scaled,
        x_mfp=x_mfp,
        rho=rho,
        ux=ux,
        T=T,
        qx=qx,
        sigma_xx=sig,
        sig=sig,
        states=np.array([
            states["rho1"], states["u1"], states["T1"],
            states["rho2"], states["u2"], states["T2"]
        ]),
        xhalf_mfp=np.array(xhalf_mfp),
        kn_eff=np.array(1.0/(2.0*xhalf_mfp)),
    )
    print(f"[saved] {path}")


def plot_npz(path, out, title):
    z = np.load(path)
    x = z["x"]
    keys = [
        ("rho", r"$\rho$"),
        ("ux", r"$u_x$"),
        ("T", r"$T$"),
        ("qx", r"$q_x$"),
        ("sigma_xx", r"$\sigma_{xx}$"),
    ]

    fig, axes = plt.subplots(5, 1, figsize=(9.0, 10.5), sharex=True)
    for ax, (k, lab) in zip(axes, keys):
        ax.plot(x, z[k], lw=2.2)
        ax.set_ylabel(lab)
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel(r"scaled coordinate $x/(2L_\lambda)$")
    fig.suptitle(title)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    print(f"[plot] {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ref/standing_M2_conservative_dvm.npz")
    ap.add_argument("--fig", default="figures/standing_M2_conservative_dvm_profiles.png")
    ap.add_argument("--M1", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=5.0/3.0)
    ap.add_argument("--rho1", type=float, default=1.0)
    ap.add_argument("--T1", type=float, default=1.0)
    ap.add_argument("--xhalf-mfp", type=float, default=30.0)
    ap.add_argument("--nx", type=int, default=1200)
    ap.add_argument("--nvx", type=int, default=48)
    ap.add_argument("--nvy", type=int, default=18)
    ap.add_argument("--nvz", type=int, default=18)
    ap.add_argument("--vmax", type=float, default=12.0)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--cfl", type=float, default=0.35)
    ap.add_argument("--center-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=3000)
    ap.add_argument("--corr-iters", type=int, default=4)
    ap.add_argument(
        "--viscosity-exponent",
        type=float,
        default=None,
        help=(
            "Use local tau=(T/T1)^phi*(p1/p); omit to preserve the historical "
            "constant-tau=1 calculation"
        ),
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()

    if args.viscosity_exponent is not None and args.viscosity_exponent < 0.0:
        ap.error("--viscosity-exponent must be nonnegative")

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32

    print(f"[device] {device}, dtype={dtype}")

    states = normal_shock_states(args.M1, args.gamma, args.rho1, args.T1)
    print("[states]", states)

    v, v2, w = make_vgrid(args.nvx, args.nvy, args.nvz, args.vmax, device, dtype)
    print(f"[vgrid] Nv={v.shape[0]} = {args.nvx}x{args.nvy}x{args.nvz}, vmax={args.vmax}")

    ML = state_maxwellian(v, v2, w, states["rho1"], states["u1"], states["T1"])
    MR = state_maxwellian(v, v2, w, states["rho2"], states["u2"], states["T2"])

    for name, M in [("left", ML), ("right", MR)]:
        rho, ux, T, qx, sig = moments(M[None, :], v, v2, w)
        print(
            f"[quad check] {name}: rho={float(rho):.8f}, ux={float(ux):.8f}, T={float(T):.8f}, "
            f"q={float(qx):.3e}, sig={float(sig):.3e}"
        )

    x = torch.linspace(-args.xhalf_mfp, args.xhalf_mfp, args.nx, device=device, dtype=dtype)
    dx = float((x[1]-x[0]).detach().cpu())
    dt = args.cfl*dx/args.vmax
    print(f"[x] [-{args.xhalf_mfp},{args.xhalf_mfp}], nx={args.nx}, dx={dx:.4e}, dt={dt:.4e}")

    H = 0.5*(1.0 + torch.tanh(x/3.0))
    rho0 = (1-H)*states["rho1"] + H*states["rho2"]
    ux0 = (1-H)*states["u1"] + H*states["u2"]
    T0 = (1-H)*states["T1"] + H*states["T2"]

    f = conservative_discrete_maxwellian(v, v2, w, rho0, ux0, T0, niter=args.corr_iters)

    pos = v[:, 0] > 0
    neg = v[:, 0] < 0
    rho_mid = 0.5*(states["rho1"] + states["rho2"])
    last_rho = None

    running_out = str(Path(args.out).with_name(Path(args.out).stem + "_running.npz"))

    for step in range(1, args.steps+1):
        f_left = torch.cat([ML[None, :], f[:-1]], dim=0)
        f_right = torch.cat([f[1:], MR[None, :]], dim=0)

        df_pos = (f - f_left)/dx
        df_neg = (f_right - f)/dx
        df = torch.where((v[:,0] >= 0)[None, :], df_pos, df_neg)

        fstar = f - dt*v[None, :, 0]*df
        fstar[0, pos] = ML[pos]
        fstar[-1, neg] = MR[neg]
        fstar = torch.clamp(fstar, min=1.0e-30)

        rho, ux, T, qx, sig = moments(fstar, v, v2, w)
        Mloc = conservative_discrete_maxwellian(v, v2, w, rho, ux, T, niter=args.corr_iters)

        if args.viscosity_exponent is None:
            relaxation = math.exp(-dt)
        else:
            tau = local_bgk_relaxation_time(
                rho,
                T,
                viscosity_exponent=args.viscosity_exponent,
                rho_ref=args.rho1,
                temperature_ref=args.T1,
            )
            relaxation = torch.exp(-dt/tau)[:, None]
        f = Mloc + (fstar - Mloc)*relaxation
        f = torch.clamp(f, min=1.0e-30)
        f[0, pos] = ML[pos]
        f[-1, neg] = MR[neg]

        if step % args.center_every == 0:
            rho, ux, T, qx, sig = moments(f, v, v2, w)
            xs = find_crossing(x, rho, rho_mid)
            if abs(xs) > 1.0e-10:
                f = recenter_f(f, x, xs, ML, MR)

        if step == 1 or step % args.save_every == 0 or step == args.steps:
            rho, ux, T, qx, sig = moments(f, v, v2, w)
            xs = find_crossing(x, rho, rho_mid)

            maxdrho = 0.0
            if last_rho is not None:
                maxdrho = float(torch.max(torch.abs(rho-last_rho)).detach().cpu())
            last_rho = rho.detach().clone()

            print(
                f"[step] {step:7d}/{args.steps} center={xs:+.4e} "
                f"rhoL={float(rho[0]):.6f} rhoR={float(rho[-1]):.6f} "
                f"uL={float(ux[0]):.6f} uR={float(ux[-1]):.6f} "
                f"TL={float(T[0]):.6f} TR={float(T[-1]):.6f} "
                f"maxdrho={maxdrho:.3e}",
                flush=True
            )

            x_mfp = x.detach().cpu().numpy()
            x_scaled = x_mfp/(2.0*args.xhalf_mfp)
            save_npz(
                running_out,
                x_scaled,
                x_mfp,
                rho.detach().cpu().numpy(),
                ux.detach().cpu().numpy(),
                T.detach().cpu().numpy(),
                qx.detach().cpu().numpy(),
                sig.detach().cpu().numpy(),
                states,
                args.xhalf_mfp
            )

    rho, ux, T, qx, sig = moments(f, v, v2, w)
    xs = find_crossing(x, rho, rho_mid)
    f = recenter_f(f, x, xs, ML, MR)
    rho, ux, T, qx, sig = moments(f, v, v2, w)

    x_mfp = x.detach().cpu().numpy()
    x_scaled = x_mfp/(2.0*args.xhalf_mfp)

    save_npz(
        args.out,
        x_scaled,
        x_mfp,
        rho.detach().cpu().numpy(),
        ux.detach().cpu().numpy(),
        T.detach().cpu().numpy(),
        qx.detach().cpu().numpy(),
        sig.detach().cpu().numpy(),
        states,
        args.xhalf_mfp
    )

    title = f"Conservative DVM BGK normal shock, M1={args.M1}, xhalf={args.xhalf_mfp} mfp"
    plot_npz(args.out, args.fig, title)


if __name__ == "__main__":
    main()
