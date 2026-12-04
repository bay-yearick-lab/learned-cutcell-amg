<p align="center">
  <img src="assets/hero.png" alt="learned-cutcell-amg: two-level AI-guided multigrid on an anisotropic cut-cell mesh" width="100%">
</p>

# learned-cutcell-amg

[![License: MIT](https://img.shields.io/badge/license-MIT-0F9D8A.svg)](LICENSE)
[![PyTorch | JAX | Warp](https://img.shields.io/badge/GPU-PyTorch%20%7C%20JAX%20%7C%20NVIDIA%20Warp-3D5A80.svg)](src/learned_cutcell_amg/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1B2A41.svg)](pyproject.toml)

Yong Yi Bay

## Overview

When an embedded boundary cuts a Cartesian grid under rotated anisotropic diffusion, classical smoothed-aggregation multigrid (SA-AMG) struggles for two reasons: its prolongation uses a single global scalar damping parameter $\omega$, and GPU-parallel diagonal smoothers cannot relax strong off-diagonal couplings along the anisotropy axis.

This repository co-designs the multigrid hierarchy and smoother with machine learning *inside* preconditioned conjugate gradient (PCG), while keeping every algebraic invariant exact by construction:

- **Cut-cell aggregation $E$.** Sliver cells down to volume fraction $\alpha = 10^{-5}$ are absorbed into well-posed root cells via bilinear polynomial-preserving extrapolation ($A = E^\top A_{\mathrm{raw}} E$, $M = E^\top M_{\mathrm{raw}} E$). Mass conditioning drops from $6.03 \times 10^9$ to $63.6$, discrete flux conservation holds to $1.04 \times 10^{-16}$, and $L^2$ convergence stays second order (`2.04, 2.00, 2.01`).
- **Structure-preserving coarse space $P_\theta$.** Parameterized as a rotation-invariant residual around classical SA-AMG on a fixed 2-hop sparsity pattern, $P_\theta = P_{\mathrm{SA}} + \Delta P_\theta$, with an exact zero-row-sum projection on non-Dirichlet rows. Partition of unity holds to $\|P_\theta \mathbf{1} - \mathbf{1}\|_\infty \le 4.4 \times 10^{-16}$, guaranteeing a strictly SPD Galerkin coarse operator $A_c = P_\theta^\top A P_\theta$.
- **GPU-parallel Gershgorin-SPD neural SPAI-1 smoother $M_S^{-1}(\phi)$.** On the sparsity pattern of $A$, a symmetric edge network predicts $M_S^{-1} = D^{-1/2}\tilde{S} D^{-1/2}$ with $\tilde{S}_{ii} = 1$ and symmetric Gershgorin row scaling $\tilde{S}_{ij} = \min(\sigma_i, \sigma_j) v_{ij}$ ($\sum_{j \neq i}|\tilde{S}_{ij}| \le 0.85$). Every eigenvalue of $\tilde{S}$ lies in $[0.15, 1.85]$ for all $\phi$, giving a provably SPD smoother executed as one GPU-parallel **NVIDIA Warp** CSR SpMV.
- **Implicit differentiation and hybrid refinement.** $O(1)$-memory adjoint solves in `jax.custom_vjp` (`jax.jit`) and PyTorch `autograd.Function` verify against finite differences to $3.85 \times 10^{-8}$ and invert 374 heterogeneous element diffusivities on a cut domain in `0.39 s` on GPU, alongside a 2D Fourier Neural Operator warm-starter and residual-history online solver controller.

<p align="center">
  <img src="assets/fig_multigrid_anatomy.png" alt="Multigrid hierarchy: 16:1 aggregates, classical vs learned coarse basis function, and learned SPAI-1 smoother stencil" width="100%">
</p>

*Multigrid operator anatomy on an anisotropic cut-cell ellipse ($\gamma = 50$, rotated $45^\circ$, sliver $\alpha = 10^{-5}$). **A:** 16:1 coarse aggregates and sliver band eliminated by $E$. **B:** A single coarse basis function $\phi_J$ — classical SA-AMG smears isotropically while $P_\theta$ aligns with the strong diffusion axis and wraps cleanly around the cut boundary. **C:** Actual trained SPAI-1 smoother weights ($+0.18, +0.19$ along the strong axis; $-0.02$ orthogonal), providing directional relaxation in one parallel CSR SpMV.*

## Verify in four seconds

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
make test      # 14 tests: conservation, MMS order, partition of unity, Gershgorin SPD, FD grads, Warp parity
make verify    # 4-second end-to-end check across all modules
```

## Benchmarks (RTX 5060 Ti, FP64)

Trained solver-in-the-loop for 30.8 s on 11 small grids ($24^2$–$28^2$) and evaluated zero-shot on unseen cut geometries, unseen anisotropy angles, sliver ratios down to $10^{-5}$, and unseen grids up to $224^2$ (46,478 active unknowns).

| Evaluation | Measured result |
| --- | --- |
| Convergence across 25 unseen cuts ($\gamma \in [1, 100]$, 16:1 coarsening) | Mean **19.3 iters** to $10^{-10}$ vs **36.1** SA-AMG (**46.5% fewer**, wins **25/25**), **35.0** same-sparsity 2-Pass SA-AMG (**44.9% fewer**), **66.0** UA-AMG, **268.6** Jacobi-PCG |
| Zero-shot mesh scaling ($24^2$–$28^2 \to 224^2$, 46,478 DOFs) | **22 iters** vs **43** SA-AMG (**49% fewer**) and **1,323** Jacobi-PCG |
| Solver failure rate (25 sliver stress cases to $\alpha = 10^{-5}$) | **0 / 25 failures**; mass conditioning **63.6** vs **6.03e9** unaggregated |
| Conservation and algebraic invariants | Flux conservation **1.04e-16**; partition of unity **4.4e-16**; Gershgorin SPD $\lambda(\tilde{S}) \in [0.15, 1.85]$ |
| Correctness and implicit adjoints | MMS $L^2$ order **2.04, 2.00, 2.01**; `jax.custom_vjp` FD grad error **3.85e-8**; 374 diffusivities inverted in **0.39 s** on GPU |
| End-to-end Warp GPU timing and memory | **34.98 ms** at 46,478 DOFs (**85.3 MB**): **15.6×** faster than CPU Jacobi (**15.9×** at 34k DOFs), **2.64×** faster than CPU SA-AMG; GPU/CPU parity **1.14e-15** |

<p align="center">
  <img src="assets/card_convergence.png" alt="46.5% fewer PCG iterations across 25 unseen cut-cell geometries" width="96%">
</p>

<p align="center">
  <img src="assets/card_gpu_scaling.png" alt="Zero-shot mesh scaling to 46,478 DOFs and RTX 5060 Ti Warp GPU timing" width="96%">
</p>

| Grid | Active DOFs | Coarse DOFs | Jacobi-PCG (CPU) | SA-AMG (CPU) | Learned AI-AMG (CPU) | Learned AI-AMG (Warp GPU) | GPU Memory | Speedup (vs Jac / SA) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $48^2$ | 2,240 | 164 | 262 it / 3.8 ms | 32 it / 2.7 ms | 15 it / 1.7 ms | 15 it / 5.36 ms | 0.9 MB | 0.7× / 0.51× |
| $64^2$ | 3,919 | 277 | 354 it / 8.0 ms | 34 it / 4.1 ms | 17 it / 2.9 ms | 17 it / 6.80 ms | 1.8 MB | 1.2× / 0.60× |
| $96^2$ | 8,684 | 590 | 544 it / 23.4 ms | 38 it / 9.5 ms | 19 it / 6.9 ms | 19 it / 6.93 ms | 5.5 MB | 3.4× / 1.37× |
| $128^2$ | 15,323 | 1,021 | 740 it / 112.6 ms | 40 it / 22.4 ms | 20 it / 15.2 ms | **20 it / 8.88 ms** | 13.1 MB | **12.7× / 2.52×** |
| $192^2$ | 34,222 | 2,236 | 1,120 it / 384.6 ms | 41 it / 53.6 ms | 22 it / 39.8 ms | **22 it / 24.23 ms** | 49.7 MB | **15.9× / 2.21×** |
| $224^2$ | 46,478 | 3,018 | 1,323 it / 544.2 ms | 43 it / 92.5 ms | 22 it / 69.8 ms | **22 it / 34.98 ms** | 85.3 MB | **15.6× / 2.64×** |

<p align="center">
  <img src="assets/card_inverse_design.png" alt="JAX custom_vjp inverse diffusivity recovery on a cut-cell domain" width="96%">
</p>

*Inverse design via `jax.custom_vjp` and `jax.jit`: the backward pass solves the adjoint system $A(\kappa)^\top \lambda = \partial\mathcal{L}/\partial u$ in $O(1)$ memory instead of unrolling through solver iterations.*

<p align="center">
  <img src="assets/card_hybrid_and_sliver.png" alt="Hybrid FNO plus AI-AMG Krylov refinement and sliver conditioning" width="96%">
</p>

## Code

- [`src/learned_cutcell_amg/cutcell.py`](src/learned_cutcell_amg/cutcell.py) — Cut-cell Q1 assembly with polygon-clipped triangle quadrature and bilinear aggregation $E$.
- [`src/learned_cutcell_amg/learned_amg.py`](src/learned_cutcell_amg/learned_amg.py) — Rotation-invariant graph features, learned prolongator $P_\theta$, Gershgorin-SPD SPAI-1 smoother, and solver-in-the-loop trainer.
- [`src/learned_cutcell_amg/warp_kernels.py`](src/learned_cutcell_amg/warp_kernels.py) — NVIDIA Warp `@wp.kernel` CSR SpMV, residual, and smoother kernels with zero-copy PyTorch interop.
- [`src/learned_cutcell_amg/implicit_diff.py`](src/learned_cutcell_amg/implicit_diff.py) — $O(1)$-memory adjoint solves in `jax.custom_vjp` and PyTorch `autograd.Function`.
- [`src/learned_cutcell_amg/hybrid_control.py`](src/learned_cutcell_amg/hybrid_control.py) — 2D FNO warm-starter and residual-history online solver controller.
- [`tests/`](tests/) — 14 unit tests covering all algebraic invariants, finite-difference gradients, and GPU parity.
