<p align="center">
  <img src="assets/hero.png" alt="learned-cutcell-amg: anisotropic cut-cell solution and zero-shot convergence to 46,478 DOFs" width="100%">
</p>

# learned-cutcell-amg

[![License: MIT](https://img.shields.io/badge/license-MIT-0F9D8A.svg)](LICENSE)
[![PyTorch | JAX | Warp](https://img.shields.io/badge/GPU-PyTorch%20%7C%20JAX%20%7C%20NVIDIA%20Warp-3D5A80.svg)](src/learned_cutcell_amg/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1B2A41.svg)](pyproject.toml)
[![Tests: 14 passing](https://img.shields.io/badge/tests-14%20passing-0F9D8A.svg)](tests/)

Yong Yi Bay

## Overview

**Structure-preserving AI-guided algebraic multigrid (AMG), GPU-parallel neural sparse approximate inverse (SPAI-1) smoothing, implicit adjoint differentiation (`JAX custom_vjp` and PyTorch), and NVIDIA Warp GPU kernels for anisotropic cut-cell PDE solvers.**

Black-box neural PDE surrogates stall at $10^{-2}$–$10^{-1}$ relative error and break discrete conservation, while classical smoothed-aggregation AMG (SA-AMG) with a single global scalar damping parameter struggles on rotated anisotropic, heterogeneous, and sharply cut embedded-boundary operators. `learned-cutcell-amg` puts machine learning *inside* the preconditioned Krylov solver while enforcing every mathematical invariant **by construction**:

1. **Exact cut-cell polynomial preservation and conservation:** Sliver cells down to volume fraction $\alpha = 10^{-5}$ are eliminated via bilinear polynomial-preserving aggregation $E$ ($A = E^\top A_{\mathrm{raw}} E$, $M = E^\top M_{\mathrm{raw}} E$), collapsing mass-matrix conditioning from **$6.03 \times 10^9$ to $63.6$**, holding discrete flux conservation to **$1.04 \times 10^{-16}$**, and preserving exact second-order $O(h^2)$ accuracy (observed $L^2$ orders `2.04, 2.00, 2.01`).
2. **Structure-preserving learned coarse space $P_\theta$:** Parameterized as a rotation-invariant residual around classical SA-AMG on a fixed 2-hop sparsity pattern, $P_\theta = P_{\mathrm{SA}} + \Delta P_\theta$, with an exact zero-row-sum projection on every non-Dirichlet DOF. This guarantees exact partition of unity $\|P_\theta \mathbf{1} - \mathbf{1}\|_\infty \le 4.4 \times 10^{-16}$ and a strictly symmetric positive-definite (SPD) Galerkin coarse operator $A_c(\theta) = P_\theta^\top A P_\theta$ for all network weights $\theta$.
3. **GPU-parallel Gershgorin-SPD Neural SPAI-1 smoother $M_S^{-1}(\phi)$:** Sequential smoothers (Gauss–Seidel, ILU) serialize on GPUs, while diagonal Jacobi/Chebyshev smoothers ignore rotated strong couplings. We learn a symmetric sparse approximate inverse $M_S^{-1}(\phi) = D^{-1/2}\tilde{S}(\phi)D^{-1/2}$ on the exact sparsity pattern of $A$ with $\tilde{S}_{ii} = 1$ and symmetric Gershgorin row scaling $\tilde{S}_{ij} = \min(\sigma_i, \sigma_j) v_{ij}$ ($\sum_{j\neq i}|\tilde{S}_{ij}| \le 0.85$). By Gershgorin's Circle Theorem, every eigenvalue of $\tilde{S}$ lies in $[0.15, 1.85]$ for all $\phi$, guaranteeing a strictly SPD two-level V-cycle preconditioner executed as a single GPU-parallel **NVIDIA Warp** CSR SpMV.
4. **Implicit differentiation & hybrid neural-operator refinement:** Exact $O(1)$-memory adjoint linear solves in both `jax.custom_vjp` (with `jax.jit` on GPU) and PyTorch `autograd.Function` recover heterogeneous diffusivity fields on cut domains (`FD grad rel err = 3.85e-8`, `0.39 s` on GPU), paired with a 2D Fourier Neural Operator (FNO) warm-starter and a residual-history online solver controller.

## Six-Metric Numerical Evaluation (RTX 5060 Ti, FP64)

All results below are measured in double precision (`float64`) after **30.8 s** of solver-in-the-loop GPU training on small grids ($24^2$–$28^2$) and evaluated **zero-shot** on unseen cut geometries, unseen anisotropy angles, sliver ratios down to $10^{-5}$, and unseen mesh sizes up to $224^2$ (**46,478 active unknowns**).

| Evaluation Criterion | Measured Result |
| --- | --- |
| **Convergence rate** (25 unseen cut geometries, $\gamma \in [1, 100]$, 16:1 coarsening) | Mean **19.3 iters** to $10^{-10}$ vs **36.1** (Classical SA-AMG, **46.5% fewer**), **35.0** (same-sparsity 2-Pass SA-AMG, **44.9% fewer**), **66.0** (UA-AMG, **70.7% fewer**), **268.6** (Jacobi-PCG, **13.9× fewer**); beats SA-AMG on **25/25** instances |
| **Zero-shot mesh scaling** (trained $24^2$–$28^2$, tested to $224^2$, 46,478 DOFs, $\gamma=50$) | **22 iters** vs **43** (SA-AMG, **49% fewer**) and **1,323** (Jacobi-PCG, **60× fewer**) |
| **Failure rate** (25 unseen cut-cell sliver stress cases down to $\alpha = 10^{-5}$) | **0 / 25 failures** for Learned AI-AMG and Online Solver Controller; mass cond **$63.6$** vs **$6.03 \times 10^9$** unaggregated |
| **Conservation & invariants** | Discrete flux conservation **$1.04 \times 10^{-16}$**; partition-of-unity error **$\le 4.4 \times 10^{-16}$**; Gershgorin SPD $\lambda(\tilde{S}) \in [0.15, 1.85]$ |
| **Correctness & implicit differentiation** | MMS $L^2$ convergence orders **`2.04, 2.00, 2.01`** (formal 2); `jax.custom_vjp` & PyTorch adjoint gradient check **$3.85 \times 10^{-8}$** vs central FD; **374** element diffusivities inverted in **0.39 s** on GPU |
| **End-to-end GPU speedup & memory** (NVIDIA Warp `@wp.kernel` on RTX 5060 Ti) | **34.98 ms** at 46,478 DOFs (**85.3 MB** device memory): **15.6× faster** than CPU Jacobi-PCG (**15.9×** at 34k DOFs) and **2.64× faster** than CPU SA-AMG; Warp GPU vs CPU parity **$1.14 \times 10^{-15}$** |

## Key Results

### 1. Generalization Across 25 Unseen Cut Geometries & Anisotropies
<p align="center">
  <img src="assets/card_convergence.png" alt="46.5% fewer iterations across 25 unseen cut-cell geometries" width="96%">
</p>

Because all edge features for $P_\theta$ and $M_S^{-1}(\phi)$ are rotation-invariant algebraic couplings (1-, 2-, and 3-hop normalized operator powers), the model trained on 11 small grids ($24^2$–$28^2$) outperforms classical SA-AMG on **25 of 25** unseen ellipses, oblique cuts, and wavy channels across anisotropy ratios $\gamma \in \{1, 10, 25, 50, 100\}$ and sliver fractions down to $10^{-5}$.

### 2. Zero-Shot Mesh Scaling & RTX 5060 Ti NVIDIA Warp GPU Timing
<p align="center">
  <img src="assets/card_gpu_scaling.png" alt="Zero-shot mesh scaling to 46,478 DOFs and RTX 5060 Ti NVIDIA Warp GPU timing" width="96%">
</p>

| Grid | Active DOFs | Coarse DOFs | Jacobi-PCG (CPU) | Classical SA-AMG (CPU) | Learned AI-AMG (CPU) | Learned AI-AMG (Warp GPU) | GPU Memory | Speedup vs CPU Jac / SA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $48^2$ | 2,240 | 164 | 262 it / 3.8 ms | 32 it / 2.7 ms | 15 it / 1.7 ms | 15 it / 5.36 ms | 0.9 MB | 0.7× / 0.51× |
| $64^2$ | 3,919 | 277 | 354 it / 8.0 ms | 34 it / 4.1 ms | 17 it / 2.9 ms | 17 it / 6.80 ms | 1.8 MB | 1.2× / 0.60× |
| $96^2$ | 8,684 | 590 | 544 it / 23.4 ms | 38 it / 9.5 ms | 19 it / 6.9 ms | 19 it / 6.93 ms | 5.5 MB | 3.4× / 1.37× |
| $128^2$ | 15,323 | 1,021 | 740 it / 112.6 ms | 40 it / 22.4 ms | 20 it / 15.2 ms | **20 it / 8.88 ms** | 13.1 MB | **12.7× / 2.52×** |
| $192^2$ | 34,222 | 2,236 | 1,120 it / 384.6 ms | 41 it / 53.6 ms | 22 it / 39.8 ms | **22 it / 24.23 ms** | 49.7 MB | **15.9× / 2.21×** |
| $224^2$ | 46,478 | 3,018 | 1,323 it / 544.2 ms | 43 it / 92.5 ms | 22 it / 69.8 ms | **22 it / 34.98 ms** | 85.3 MB | **15.6× / 2.64×** |

### 3. Implicit Differentiation (`JAX custom_vjp` & PyTorch) for Inverse Design
<p align="center">
  <img src="assets/card_inverse_design.png" alt="JAX custom_vjp PDE-constrained inverse diffusivity recovery" width="96%">
</p>

Instead of storing $O(K)$ Krylov iterates on an autograd tape, the backward pass solves the exact adjoint PDE $A(\kappa)^\top \lambda = \partial\mathcal{L}/\partial u$ in $O(1)$ memory and computes $\partial\mathcal{L}/\partial \kappa_e = -\lambda^\top A_e u$. Verified against central finite differences in `float64` to **$3.85 \times 10^{-8}$** (JAX) and $< 10^{-6}$ (PyTorch), recovering 374 unknown element diffusivities around a sharply cut obstacle in **0.39 s** on GPU.

### 4. Hybrid Neural Operator + Krylov & Sliver Conditioning Verification
<p align="center">
  <img src="assets/card_hybrid_and_sliver.png" alt="Hybrid FNO plus AI-AMG Krylov refinement and sliver conditioning verification" width="96%">
</p>

A standalone 2D Fourier Neural Operator (`CutCellFNO`) stalls at relative residual $8.4 \times 10^{-1}$ ($8.6\%$ $L^2$ error) on unseen anisotropy/angle combinations, whereas coupling FNO warm-starts (with Rayleigh–Ritz energy scaling) into `learned-cutcell-amg` reaches $4.5 \times 10^{-11}$ residual and machine-precision conservation while cutting iterations below cold start.

## Verify in Four Seconds

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
make test      # 14 mathematical invariant, gradient-check, and Warp GPU parity tests
make verify    # 4-second end-to-end verification of all 4 modules
make benchmark # Full RTX 5060 Ti training + 25-case & 224^2 scaling suite
make figures   # Regenerate all figures from results/benchmark_results.json
```

## Repository Layout

- [src/learned_cutcell_amg/cutcell.py](src/learned_cutcell_amg/cutcell.py) — Cut-cell Q1 discretization with exact polygon-clipped degree-4 triangle quadrature and bilinear polynomial-preserving aggregation $E$.
- [src/learned_cutcell_amg/learned_amg.py](src/learned_cutcell_amg/learned_amg.py) — Rotation-invariant algebraic graph extractor, structure-preserving learned prolongator $P_\theta$, Gershgorin-SPD Neural SPAI-1 smoother $M_S^{-1}(\phi)$, and solver-in-the-loop GPU trainer.
- [src/learned_cutcell_amg/warp_kernels.py](src/learned_cutcell_amg/warp_kernels.py) — Native NVIDIA Warp `@wp.kernel` CSR SpMV, fused residual, and smoother kernels with zero-copy PyTorch interop.
- [src/learned_cutcell_amg/implicit_diff.py](src/learned_cutcell_amg/implicit_diff.py) — $O(1)$-memory implicit adjoint linear solves in `jax.custom_vjp` (`jax.jit`) and PyTorch `autograd.Function`, plus PDE-constrained inverse design.
- [src/learned_cutcell_amg/hybrid_control.py](src/learned_cutcell_amg/hybrid_control.py) — 2D Fourier Neural Operator warm-starter and diagnostic + residual-history online solver controller.
- [tests/](tests/) — 14 automated tests verifying exact conservation, MMS $O(h^2)$ order, partition-of-unity, SPD Galerkin & Gershgorin bounds, PyTorch/JAX finite-difference gradients, and Warp GPU parity.
