<p align="center">
  <img src="assets/hero.png" alt="Learned Cut-Cell AMG: a two-level multigrid hierarchy on a cut-cell mesh. Fine level shows the smoothed error around two embedded bodies; coarse level shows 16:1 aggregates; lines show the learned prolongation." width="100%">
</p>

# Learned Cut-Cell AMG

[![License: MIT](https://img.shields.io/badge/license-MIT-1B2A41.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1B2A41.svg)](pyproject.toml)
[![GPU: NVIDIA Warp](https://img.shields.io/badge/GPU-NVIDIA%20Warp-0F9D8A.svg)](src/learned_cutcell_amg/warp_kernels.py)
[![Autodiff: JAX | PyTorch](https://img.shields.io/badge/adjoints-JAX%20%7C%20PyTorch-3D5A80.svg)](src/learned_cutcell_amg/implicit_diff.py)

A learned two-level algebraic multigrid preconditioner for elliptic PDEs on cut-cell (embedded-boundary) meshes. A graph network predicts the prolongator $P_\theta$ and a sparse approximate inverse smoother, and both run inside preconditioned conjugate gradient. Symmetry, partition of unity, a provably SPD smoother and discrete conservation hold exactly by construction, so the network changes how fast conjugate gradient converges without breaking the properties it relies on. The GPU path is written in NVIDIA Warp, and adjoint solves in JAX and PyTorch make the whole solver differentiable.

Yong Yi Bay

| Measured | Result |
| --- | --- |
| PCG iterations on 25 unseen cut geometries, anisotropy ratio 1 to 100 | **19.3 vs 35.0** for smoothed aggregation on the same sparsity pattern (**45% fewer**; standard SA: 36.1), better on all 25 |
| Zero-shot mesh scaling: trained on $24^2$ to $28^2$, tested on $224^2$ (46,478 unknowns) | **22 vs 38** iterations for same-sparsity SA (standard SA: 43), no retraining |
| Two-level convergence factor, anisotropy ratio 50, slivers to $\alpha = 10^{-5}$ | **0.52 vs 0.86** per cycle |
| Solve phase at 46,478 unknowns, FP64 | NVIDIA Warp GPU: **35 ms, 85 MB**, GPU/CPU parity $1.1 \times 10^{-15}$; CPU vs CPU: 70 ms vs 93 ms for SA (1.3x) |
| Small-cell problem | mass-matrix condition number **63.6** at $\alpha = 10^{-5}$ (unaggregated: $6.0 \times 10^{9}$) |
| Exact invariants | partition of unity $4.4 \times 10^{-16}$, flux conservation $1.0 \times 10^{-16}$, smoother spectrum in $[0.15, 1.85]$, $L^2$ order 2.0 |

## Overview

When an embedded boundary cuts a Cartesian grid and the diffusion is strongly anisotropic, smoothed-aggregation AMG (SA-AMG) loses its efficiency for two reasons. Its prolongator is smoothed with a single global damping parameter, so coarse basis functions spread isotropically and ignore the boundary. And point smoothers that run well on a GPU cannot relax the strong couplings along the anisotropy axis. Cut cells add a third problem: sliver cells with volume fraction near zero make the system arbitrarily ill-conditioned.

The method handles all three inside one two-level preconditioner. Polynomial-preserving cell aggregation removes the slivers before the solver sees them. A rotation-invariant graph network corrects the SA prolongator locally, on a fixed sparsity pattern, with an exact projection that keeps the partition of unity. A second network predicts a symmetric sparse approximate inverse smoother whose spectrum is bounded by a Gershgorin argument for every input. The network is trained with the solver in the loop on eleven small grids (31 s) and evaluated on geometries, anisotropy angles, sliver sizes and mesh sizes it never saw.

## Results

<p align="center">
  <img src="assets/fig_cycle.png" alt="Error after 0, 1, 3 and 6 two-level cycles for smoothed aggregation and the learned hierarchy, with the A-norm error history over 16 cycles" width="100%">
</p>

**Figure 1.** One error, two hierarchies. Both rows start from the same random error and use the same 16:1 aggregates and the same number of smoothing steps. Smoothed aggregation leaves a smooth error mode aligned with the strong diffusion direction and around the cut boundary, which it reduces by only 0.86 per cycle. The learned hierarchy removes that mode at 0.52 per cycle; after 16 cycles its error is 1,803x smaller.

<p align="center">
  <img src="assets/fig_operators.png" alt="Cut cells and aggregates, one coarse basis function from smoothed aggregation and from the learned prolongator, and one row of the learned smoother" width="100%">
</p>

**Figure 2.** What the network learns. **a.** Cut cells (shaded by volume fraction) and the 16:1 aggregates; the smallest sliver has $\alpha = 10^{-5}$. **b.** The same coarse basis function from SA-AMG and from $P_\theta$. The learned function stretches along the strong diffusion direction and wraps the boundary, while keeping $P_\theta \mathbf{1} = \mathbf{1}$ to $4.4 \times 10^{-16}$. **c.** One row of the learned smoother $\tilde S$: the largest weights couple neighbours along the strong axis. One CSR SpMV applies it.

<p align="center">
  <img src="assets/fig_robustness.png" alt="Per-geometry PCG iteration counts for 25 unseen geometries, and residual histories at 46,478 unknowns" width="100%">
</p>

**Figure 3.** Robustness on unseen problems. Left: each row is one of 25 unseen geometries (ellipses, oblique cuts, wavy walls), grouped by anisotropy ratio $\gamma$. The learned preconditioner needs fewer iterations on every one, and the gap grows with anisotropy. Right: residual histories on the $224^2$ grid, eight times finer than any training grid.

<p align="center">
  <img src="assets/fig_scaling.png" alt="PCG iterations and solve time versus number of unknowns for Jacobi, smoothed aggregation, and the learned preconditioner on CPU and GPU" width="100%">
</p>

**Figure 4.** Mesh scaling. Iteration counts stay nearly flat from 2,240 to 46,478 unknowns (15 to 22), the behaviour expected of a multigrid preconditioner, while Jacobi grows from 262 to 1,323. On the GPU the learned solver runs as NVIDIA Warp CSR kernels with zero-copy PyTorch interop and solves 46,478 unknowns in 35 ms. Times are the solve phase; setup is reported separately below.

<p align="center">
  <img src="assets/fig_conditioning.png" alt="Mass-matrix condition number versus smallest cut-cell volume fraction, and L2 error versus mesh size" width="100%">
</p>

**Figure 5.** The small-cell problem. Left: without aggregation the mass-matrix condition number grows without bound as $\alpha \to 0$ and reaches $6.0 \times 10^9$; with polynomial-preserving aggregation $E$ it stays at 63.6 for every sliver size. Right: the aggregated discretization keeps second-order accuracy for a manufactured solution with slivers present.

<p align="center">
  <img src="assets/fig_inverse.png" alt="Ground-truth and recovered diffusivity on a cut domain, and the optimization history" width="100%">
</p>

**Figure 6.** Differentiable solves. 374 cell diffusivities are recovered from the PDE state on a cut domain. The backward pass of `jax.custom_vjp` solves one adjoint system $A^\top \lambda = \partial L / \partial u$ instead of differentiating through solver iterations, so memory is independent of the iteration count. The implicit gradient matches finite differences to $3.8 \times 10^{-8}$.

Full per-grid results (RTX 5060 Ti, FP64; CPU columns use SciPy sparse). Solve columns give PCG iterations and, in parentheses, solve time in ms with setup excluded. Setup (ms) covers aggregation, prolongator, smoother and coarse factorization.

| Grid | Unknowns | Jacobi CPU | SA CPU | Learned CPU | Learned GPU | Setup SA / learned | GPU MB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48² | 2,240 | 262&nbsp;(3.8) | 32&nbsp;(2.7) | 15&nbsp;(1.7) | 15&nbsp;(5.4) | 4&nbsp;/&nbsp;14 | 0.9 |
| 64² | 3,919 | 354&nbsp;(8.0) | 34&nbsp;(4.1) | 17&nbsp;(2.9) | 17&nbsp;(6.8) | 6&nbsp;/&nbsp;25 | 1.8 |
| 96² | 8,684 | 544&nbsp;(23.4) | 38&nbsp;(9.5) | 19&nbsp;(6.9) | 19&nbsp;(6.9) | 11&nbsp;/&nbsp;57 | 5.5 |
| 128² | 15,323 | 740&nbsp;(112.6) | 40&nbsp;(22.4) | 20&nbsp;(15.2) | **20&nbsp;(8.9)** | 18&nbsp;/&nbsp;164 | 13.1 |
| 192² | 34,222 | 1,120&nbsp;(384.6) | 41&nbsp;(53.6) | 22&nbsp;(39.8) | **22&nbsp;(24.2)** | 69&nbsp;/&nbsp;309 | 49.7 |
| 224² | 46,478 | 1,323&nbsp;(544.2) | 43&nbsp;(92.5) | 22&nbsp;(69.8) | **22&nbsp;(35.0)** | 84&nbsp;/&nbsp;456 | 85.3 |

At $224^2$ the learned setup splits into graph-feature extraction (392 ms, SciPy on the CPU), network inference (41 ms on the GPU) and the Galerkin product with coarse factorization (23 ms). When one operator is reused across right-hand sides, as in implicit time stepping with fixed coefficients, setup plus GPU solves overtakes SA setup plus CPU solves from the seventh solve on ($456 + 35k < 84 + 92.5k$ for $k \ge 7$).

Which learned component does the work? PCG iterations to $10^{-10}$ on the $224^2$ grid, with each prolongator paired with each smoother (two pre- and two post-smoothing steps, Chebyshev weights):

| Prolongator | Chebyshev-Jacobi smoother | Learned SPD smoother |
| --- | ---: | ---: |
| SA, one smoothing pass | 43 | 40 |
| SA, two passes (same sparsity as $P_\theta$) | 38 | 36 |
| Learned $P_\theta$ | 27 | **22** |

At equal sparsity the learned prolongator removes 11 of the 16 saved iterations. The learned smoother saves 2 to 3 iterations on an SA hierarchy and 5 on the learned one, so the two components are trained to work together. The $96^2$ grid shows the same pattern (34, 26, 19).

## Method

- **Polynomial-preserving cell aggregation.** Cut-cell $Q_1$ elements are assembled with polygon-clipped quadrature. Nodes that only touch sliver cells are tied to well-posed root nodes by bilinear extrapolation $E$, and the solver works with $A = E^\top A_{\mathrm{raw}} E$ and $M = E^\top M_{\mathrm{raw}} E$. This keeps linear fields exact, so second-order accuracy and discrete conservation survive.
- **Structure-preserving prolongator.** $P_\theta = P_{\mathrm{SA}} + \Delta P_\theta$ on the fixed 2-hop sparsity pattern of two-pass SA. Edge features are rotation invariant. An exact zero-row-sum projection on non-Dirichlet rows gives $P_\theta \mathbf{1} = \mathbf{1}$, so the Galerkin coarse operator $A_c = P_\theta^\top A P_\theta$ is symmetric for every network output and SPD whenever $P_\theta$ has full column rank, which the GPU coarse Cholesky factorization confirms at setup.
- **SPD sparse approximate inverse smoother.** On the sparsity of $A$, a symmetric edge network predicts $M_S^{-1} = D^{-1/2} \tilde S D^{-1/2}$ with $\tilde S_{ii} = 1$ and $\tilde S_{ij} = \min(\sigma_i, \sigma_j) v_{ij}$, scaled so each off-diagonal row sum is at most 0.85. By Gershgorin, $\lambda(\tilde S) \in [0.15, 1.85]$ for all parameters, so the smoother is SPD by construction. Applying it costs one CSR SpMV; two Chebyshev-weighted steps are used before and after the coarse correction.
- **Solver-in-the-loop training.** The loss is the $A$-norm error reduction after three unrolled two-level cycles on batches of random vectors, differentiated end to end on the GPU.
- **Differentiable solves.** `jax.custom_vjp` (under `jax.jit`) and a PyTorch `autograd.Function` replace backpropagation through iterations with one adjoint solve.

## Reproducing

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
make test        # 14 tests: conservation, MMS order, partition of unity, SPD smoother, FD gradients, Warp parity
make verify      # end-to-end check, under ten seconds on one GPU
make benchmark   # retrains (31 s) and writes results/benchmark_results.json
make ablation    # setup timings and prolongator/smoother ablation, results/setup_and_ablation.json
make figures     # regenerates every figure in assets/ from the model and results
```

Expected `make verify` output (RTX 5060 Ti):

```
1. Cut-cell conservation residual : 1.04e-16
   Mass cond (sliver 1e-5)        : aggregated=63.57, unaggregated=6.03e+09
2. Unseen ellipse cut (anisotropy=40, sliver=1e-5, n=1572):
   Jacobi-PCG       : 213 iters (rel=8.89e-11)
   Classical UA-AMG :  64 iters (rel=8.31e-11)
   Classical SA-AMG :  29 iters (rel=4.72e-11)
   Learned AMG      :  14 iters (rel=4.26e-11, PU err=4.4e-16)
3. NVIDIA Warp (cuda:0): 14 iters, 5.44 ms, CPU parity=1.25e-15
4. JAX custom_vjp inverse design: FD grad rel err=1.59e-09, state L2 err=5.265e-03
All verification checks passed in 6.0 s.
```

## Layout

| Component | File |
| --- | --- |
| Cut-cell $Q_1$ assembly, polygon clipping, aggregation $E$ | [`cutcell.py`](src/learned_cutcell_amg/cutcell.py) |
| Graph features, learned $P_\theta$, SPD smoother, training loop | [`learned_amg.py`](src/learned_cutcell_amg/learned_amg.py) |
| PCG, SA/UA aggregation, classical two-level cycle | [`solvers.py`](src/learned_cutcell_amg/solvers.py) |
| Warp CSR SpMV, residual, smoother and PCG kernels | [`warp_kernels.py`](src/learned_cutcell_amg/warp_kernels.py) |
| Adjoint solves in JAX and PyTorch | [`implicit_diff.py`](src/learned_cutcell_amg/implicit_diff.py) |
| Fourier neural operator warm start, residual-history solver controller | [`hybrid_control.py`](src/learned_cutcell_amg/hybrid_control.py) |
| Benchmark, verification, figures | [`scripts/`](scripts/) |
| Numerical validation tests | [`tests/`](tests/) |

## Citation

```bibtex
@software{bay2026learnedcutcellamg,
  author = {Bay, Yong Yi},
  title  = {Learned Cut-Cell {AMG}: structure-preserving learned algebraic multigrid for embedded-boundary {PDEs}},
  year   = {2026},
  url    = {https://github.com/bay-yearick-lab/learned-cutcell-amg}
}
```

## License

MIT. See [LICENSE](LICENSE).
