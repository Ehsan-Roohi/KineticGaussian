# MCWGO prior-art audit and falsifiable protocol

Last literature check: 2026-08-27.

This document prevents the prototype from being described more broadly than
the evidence allows. It is a technical literature audit, not a patentability
opinion and not a claim that no uncatalogued paper exists.

## Result of the novelty search

The broad idea **"interpolate Gaussian mixtures with optimal transport" is not
new**. Optimal transport has also already been used to augment and reduce BGK
distribution snapshots. A manuscript based on this repository must not claim
either of those ideas as a first.

| Existing idea | Closest source found | Consequence for our claim |
|---|---|---|
| Optimal-transport interpolation/augmentation of BGK distributions followed by POD | Bernard, Iollo, and Riffaud, *J. Comput. Phys.* 373 (2018), 545--570, [doi:10.1016/j.jcp.2018.07.001](https://doi.org/10.1016/j.jcp.2018.07.001) | `OT for BGK` is prior art. |
| A transport metric, interpolation, and averaging directly in GMM space | Chen, Georgiou, and Tannenbaum, *IEEE Access* 7 (2019), [doi:10.1109/ACCESS.2018.2889838](https://doi.org/10.1109/ACCESS.2018.2889838) | Component-level Gaussian Wasserstein transport is prior art. |
| Wasserstein-type distance on GMMs | Delon and Desolneux, *SIAM J. Imaging Sci.* 13 (2020), [doi:10.1137/19M1301047](https://doi.org/10.1137/19M1301047) | The underlying GMM metric is not a new mathematical construction here. |
| Nonlinear reduced bases built from mixture-Wasserstein barycenters | Dalery, Dusson, Ehrlacher, and Lozinski, [arXiv:2307.15423](https://arxiv.org/abs/2307.15423) | GMM barycenters for parametric model reduction are prior art. |
| Marginal-constrained Gaussian/GMM Wasserstein barycenters | Dalery, Dusson, and Ehrlacher, *SIAM J. Matrix Anal. Appl.* 47 (2026), [doi:10.1137/24M1693349](https://doi.org/10.1137/24M1693349) | A constraint-aware barycenter alone is not a safe novelty claim. |
| Continuous parametric manifolds of GMM parameters | Liu et al., PRIMAL-GMM, *IEEE TPAMI* 44 (2022), [publisher page](https://www.computer.org/csdl/journal/tp/2022/06/09312476/1q2gryGoFFe) | Learning a continuous GMM manifold is prior art. |
| A network that maps conditions to Gaussian-mixture parameters | Bishop, *Mixture Density Networks* (1994), [institutional record](https://research.aston.ac.uk/en/publications/mixture-density-networks/) | `neural network + Gaussian mixture` is prior art. |
| Physics regularization of a mixture-density network | Chen, Yu, and Liu, *Reliab. Eng. Syst. Saf.* 228 (2022), [doi:10.1016/j.ress.2022.108823](https://doi.org/10.1016/j.ress.2022.108823) | A generic physics-guided GMM loss is prior art. |
| Gaussian random features for shift-invariant kernels | Rahimi and Recht, NeurIPS 2007, [proceedings](https://papers.nips.cc/paper_files/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html) | Calling RBF conditioning a Gaussian analogue of Fourier features is misleading. |

The closest kinetic paper, Bernard et al., transports full BGK snapshots to
improve a linear POD basis. The present prototype instead fits a positive
phase-space GMM at each training Mach, transports its Gaussian atoms, decodes a
held-out Mach directly as a positive distribution, and audits transport and
high-order moments. That difference is specific and testable, but it is not a
license to claim a new optimal-transport theory.

## Narrow claim worth testing

The defensible research hypothesis is the **combination** below:

1. independent positive compact GMMs in normalized `(x,vx,vy,vz)` phase space;
2. component registration using the exact Gaussian squared-Wasserstein cost and
   balanced entropic transport;
3. local Mach conditioning, with a Gaussian-RBF registered baseline and a
   bracketed GMM displacement interpolant;
4. a positive exponential projection whose `rho`, `ux`, and `T` targets are
   inferred only from training cases;
5. strict leave-one-Mach-out evaluation of the held-out distribution plus
   `qx`, `sigma_xx`, `M300`, `M400`, and `M400neq` on the original DVM
   quadrature.

We call this prototype a **moment-guided component-Wasserstein Gaussian
operator (MCWGO)**. Until the numerical results exist, use wording such as
"we test" or "we investigate". Do not write "first", "solves interpolation",
"physics preserving", or "generalizes" merely because the algorithm runs.

## Five-stage falsification experiment

### Stage 1: independent anchor fits

Fit one positive phase-space Gaussian mixture at every training Mach with a
coordinate normalizer computed from training domains only. Save each best
checkpoint and its fit history.

### Stage 2: Gaussian-component transport

Compute pairwise exact Gaussian `W2^2` costs, solve balanced entropic OT, and
save the plans and their marginal residuals. This stage tests whether kernel
permutation can be resolved geometrically rather than by parameter index.

### Stage 3: strict leave-one-Mach-out split

Remove a complete interior Mach state. The held-out NPZ may be named in the
manifest but its distribution is not opened while the fits, transport plans,
decoder, or moment guide are constructed.

### Stage 4: controlled decoder comparison

Construct four decoders from identical training folds:

- the existing polynomial conditional Gaussian model;
- OT-registered Euclidean Gaussian-RBF averaging;
- bracketed GMM-Wasserstein displacement interpolation;
- the same Wasserstein decoder with a positive training-only low-moment
  projection.

This separation shows whether any gain comes from locality, Wasserstein
geometry, or the moment guide.

### Stage 5: held-out transport-fidelity audit

Only now open the held-out DVM state. Reintegrate each prediction with its
velocity quadrature and report phase-space relative error, quadrature-weighted
phase error, every available moment error, projection convergence, storage,
profiles, and a cross-fold comparison figure.

## Decision rule

The idea is supported only if the result is reproducible across at least M3 and
M6 and the Wasserstein/projected variants improve held-out **transport moments**
without hiding a worse phase-distribution error or projection failures. A gain
only in `rho`, `ux`, or `T` is insufficient because those quantities directly
guide the projection. Failure is an acceptable and informative outcome.

## Known limitations of this prototype

- Gaussian component masses are obtained by integrating fitted kernels over
  unbounded normalized phase space, although the physical spatial coordinate
  is bounded. This is a registration surrogate, not a physical probability
  normalization.
- Entropic OT and top-pair sparsification approximate a GMM displacement
  interpolant; they do not equal exact Wasserstein transport between the full
  mixtures.
- The low-order guide is empirical interpolation across training profiles, not
  a governing-equation solver.
- M3 and M6 are two falsification folds, not evidence of universal Mach or
  collision-model generalization.
