<p align="center">
  <img src="assets/hero.png" alt="Learned Cut-Cell AMG: a two-level multigrid hierarchy on a cut-cell mesh. Fine level shows the smoothed error around two embedded bodies; coarse level shows 16:1 aggregates; lines show the learned prolongation." width="100%">
</p>

# Learned Cut-Cell AMG

[![tests](https://github.com/bay-yearick-lab/learned-cutcell-amg/actions/workflows/tests.yml/badge.svg)](https://github.com/bay-yearick-lab/learned-cutcell-amg/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-1B2A41.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1B2A41.svg)](pyproject.toml)
[![GPU: NVIDIA Warp](https://img.shields.io/badge/GPU-NVIDIA%20Warp-0F9D8A.svg)](src/learned_cutcell_amg/warp_kernels.py)
[![Autodiff: JAX | PyTorch](https://img.shields.io/badge/adjoints-JAX%20%7C%20PyTorch-3D5A80.svg)](src/learned_cutcell_amg/implicit_diff.py)

A learned two-level algebraic multigrid preconditioner for elliptic PDEs on cut-cell (embedded-boundary) meshes. Two small per-edge networks, applied to local features of the matrix graph, predict the prolongator $P_\theta$ and a sparse approximate inverse smoother, and both run inside preconditioned conjugate gradient. Symmetry, partition of unity, a provably SPD smoother and discrete conservation hold exactly by construction, so the network changes how fast conjugate gradient converges without breaking the properties it relies on. The GPU path is written in NVIDIA Warp, and adjoint solves in JAX and PyTorch make the whole solver differentiable.

Yong Yi Bay

| Measured | Result |
| --- | --- |
| PCG iterations on 25 unseen cut geometries, anisotropy ratio 1 to 100 | **19.3 vs 35.0** for smoothed aggregation on the same sparsity pattern (**45% fewer**; standard SA: 36.1), better on all 25 |
| External baseline: [PyAMG](https://github.com/pyamg/pyamg) 5.4.1 on the same 25 geometries | **19.3 vs 25.5** for default PyAMG smoothed aggregation (fewer on 20 of 25). **Tuned PyAMG is better: 14.1**, fewer than learned on all 25 ([comparison](#comparison-with-pyamg)) |
| Zero-shot mesh scaling: trained on $24^2$ to $28^2$, tested on $224^2$ (46,478 unknowns) | **22 vs 38** iterations for same-sparsity SA (standard SA: 43; PyAMG default: 38; tuned PyAMG: 20), no retraining |
| Two-level convergence factor, anisotropy ratio 50, slivers to $\alpha = 10^{-5}$ | **0.52 vs 0.86** per cycle |
| Solve phase at 46,478 unknowns, FP64 | NVIDIA Warp GPU: **35 ms, 85 MB**, GPU/CPU parity $1.1 \times 10^{-15}$; CPU vs CPU: 70 ms vs 93 ms for SA (1.3x) |
| Small-cell problem | mass-matrix condition number **63.6** at $\alpha = 10^{-5}$ (unaggregated: $6.0 \times 10^{9}$) |
| Exact invariants | partition of unity $4.4 \times 10^{-16}$, flux conservation $1.0 \times 10^{-16}$, smoother spectrum in $[0.15, 1.85]$, $L^2$ order 2.0 |

## Overview

When an embedded boundary cuts a Cartesian grid and the diffusion is strongly anisotropic, smoothed-aggregation AMG (SA-AMG) loses its efficiency for two reasons. Its prolongator is smoothed with a single global damping parameter, so coarse basis functions spread isotropically and ignore the boundary. And point smoothers that run well on a GPU cannot relax the strong couplings along the anisotropy axis. Cut cells add a third problem: sliver cells with volume fraction near zero make the system arbitrarily ill-conditioned.

The method handles all three inside one two-level preconditioner. Polynomial-preserving cell aggregation removes the slivers before the solver sees them. A per-edge network on rotation-invariant features corrects the SA prolongator locally, on a fixed sparsity pattern, with an exact projection that keeps the partition of unity. A second network predicts a symmetric sparse approximate inverse smoother whose spectrum is bounded by a Gershgorin argument for every input. The network is trained with the solver in the loop on eleven small grids (31 s) and evaluated on geometries, anisotropy angles, sliver sizes and mesh sizes it never saw.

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

### Comparison with PyAMG

The SA baselines above are this repo's own two-level code. [`scripts/pyamg_baseline.py`](scripts/pyamg_baseline.py) runs PyAMG 5.4.1 `smoothed_aggregation_solver` as a V-cycle preconditioner on the same problems, with the same PCG and the same stopping test ($x_0 = 0$, $\lVert r \rVert_2 / \lVert b \rVert_2 \le 10^{-10}$). It sweeps 30 configurations:

- strength of connection: symmetric with $\theta \in \{0, 0.1, 0.25, 0.5\}$, or evolution;
- smoother: symmetric Gauss-Seidel, Jacobi, or degree-3 Chebyshev;
- prolongator smoothing: Jacobi or energy minimization.

"Tuned" is the configuration with the fewest mean iterations on the 25 geometries. It is selected on the test set itself, which favours PyAMG. CPU times are single-threaded; the learned setup runs its network inference on the GPU. All numbers are in [`results/pyamg_baseline.json`](results/pyamg_baseline.json).

| Preconditioner | 25 geometries: mean iterations | Operator complexity | $224^2$: iterations | Setup (ms) | CPU solve (ms) | Levels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Learned (this repo) | 19.3 | 1.15 | 22 | 498 | 59 | 2 |
| SA, same sparsity (this repo) | 35.0 | 1.15 | 38 | 110 | 68 | 2 |
| PyAMG, default settings | 25.5 | 1.13 | 38 | 38 | 112 | 5 |
| PyAMG tuned: evolution strength, energy-min interpolation, symmetric Gauss-Seidel | **14.1** | 1.29 | **20** | 121 | 72 | 6 |
| PyAMG tuned, two levels | **13.0** | 1.24 | **18** | 67 | 58 | 2 |
| PyAMG tuned, two levels, this repo's 16:1 aggregates | 25.1 | 1.06 | 28 | 61 | 69 | 2 |
| PyAMG tuned, Chebyshev smoother instead of Gauss-Seidel | 17.7 | 1.29 | 27 | 145 | 71 | 6 |

PyAMG closes the gap and overtakes the learned method.

- **Default PyAMG.** The learned hierarchy needs fewer iterations on the 20 anisotropic geometries. Default PyAMG wins on the 5 isotropic ones (9 to 11 iterations against 12).
- **Tuned PyAMG.** Fewer iterations than the learned hierarchy on all 25 geometries, and at $224^2$ 18 to 20 iterations against 22. Its setup is 4 to 7 times cheaper, and its CPU solve time is about the same.
- **Where the learned prolongator still wins.** On the same 16:1 aggregates and two levels (3,018 coarse unknowns at $224^2$), tuned PyAMG needs 25.1 and 28 iterations against 19.3 and 22, so on fixed aggregates the learned interpolation beats energy minimization. PyAMG's own aggregation is finer, though (5,349 coarse unknowns at $224^2$), and that more than makes up the difference.
- **GPU-parallel smoothers.** Symmetric Gauss-Seidel is sequential, so it is not a fair stand-in for a GPU smoother. With Chebyshev instead, tuned PyAMG needs 17.7 iterations on the 25 geometries: the learned hierarchy needs fewer on 11 of them. At $224^2$ it needs 26 to 27 against 22.

The fair GPU comparison is AmgX, which has not been run yet.

### Multilevel solve on `warp.optim.linear` (preview)

[`warp_multigrid.py`](src/learned_cutcell_amg/warp_multigrid.py) removes the dense coarse solve. Level 0 keeps the learned prolongator and the learned smoother; below it, the repo's geometric aggregation recurses (2x2 blocks of aggregates, one SA smoothing pass) down to at most 1,000 unknowns, and every coarse level is smoothed with `warp.optim.linear.Chebyshev` (degree 2, `lower_fraction=0.1`). The V-cycle is a `warp.optim.linear.LinearOperator` passed to `warp.optim.linear.cg`, which captures the whole solve in one CUDA graph with a device-side stopping test. [`scripts/warp_multilevel.py`](scripts/warp_multilevel.py) writes [`results/warp_multilevel.json`](results/warp_multilevel.json). Same problem as above, FP64, $x_0 = 0$, $\lVert r \rVert_2 / \lVert b \rVert_2 \le 10^{-10}$, solve phase only:

| Grid | Unknowns | Two-level, `warp_kernels.py` | Multilevel, `warp.optim.linear` | Levels |
| ---: | ---: | ---: | ---: | ---: |
| 224² | 46,478 | 24&nbsp;(35.6 ms)* | 23&nbsp;(8.8 ms) | 3 |
| 448² | 184,701 | 28&nbsp;(311.2 ms) | 26&nbsp;(30.8 ms) | 4 |
| 1024² | 961,411 | does not fit: dense coarse factor of 29 GB | 29&nbsp;(127.9 ms) | 6 |

\* The existing path tests convergence every 4 iterations, so it stops at 24; the exact count, 22, is the one in the per-grid table above.

Why Chebyshev on the coarse levels: the network predicts operators for the fine matrix only, so coarse levels need a classical smoother, and their Galerkin operators are not M-matrices. At 1024² the largest eigenvalue of $D^{-1} A_\ell$ ranges from 2.09 to 5.17 across the coarse levels, so a fixed Jacobi weight such as 2/3 is not a contraction on every level. Chebyshev's default Gershgorin bound covers the spectrum of each level by construction, with no eigenvalue estimate. With the hierarchy fixed and two smoothing steps, swapping the coarse-level smoother for damped Jacobi or FSAI changes the 1024² solve time by under 5% (FSAI adds 74 ms of setup).

`warp.optim.linear.Chebyshev` is proposed in [NVIDIA/warp#2513](https://github.com/NVIDIA/warp/issues/2513) and is not in a Warp release yet. Until it is, `warp_kernels.py` stays the default GPU path, and the Chebyshev test skips on released Warp.

## Method

- **Polynomial-preserving cell aggregation.** Cut-cell $Q_1$ elements are assembled with polygon-clipped quadrature. Nodes that only touch sliver cells are tied to well-posed root nodes by bilinear extrapolation $E$, and the solver works with $A = E^\top A_{\mathrm{raw}} E$ and $M = E^\top M_{\mathrm{raw}} E$. This keeps linear fields exact, so second-order accuracy and discrete conservation survive.
- **Structure-preserving prolongator.** $P_\theta = P_{\mathrm{SA}} + \Delta P_\theta$ on the fixed 2-hop sparsity pattern of two-pass SA. Each entry is predicted by an MLP from 11 rotation-invariant features of its edge and endpoints; there is no message passing, so the receptive field is the 2-hop pattern itself. An exact zero-row-sum projection on non-Dirichlet rows gives $P_\theta \mathbf{1} = \mathbf{1}$, so the Galerkin coarse operator $A_c = P_\theta^\top A P_\theta$ is symmetric for every network output and SPD whenever $P_\theta$ has full column rank, which the GPU coarse Cholesky factorization confirms at setup.
- **SPD sparse approximate inverse smoother.** On the sparsity of $A$, a symmetric edge network predicts $M_S^{-1} = D^{-1/2} \tilde S D^{-1/2}$ with $\tilde S_{ii} = 1$ and $\tilde S_{ij} = \min(\sigma_i, \sigma_j) v_{ij}$, scaled so each off-diagonal row sum is at most 0.85. By Gershgorin, $\lambda(\tilde S) \in [0.15, 1.85]$ for all parameters, so the smoother is SPD by construction. Applying it costs one CSR SpMV; two Chebyshev-weighted steps are used before and after the coarse correction.
- **Solver-in-the-loop training.** The loss is the $A$-norm error reduction after three unrolled two-level cycles on batches of random vectors, differentiated end to end on the GPU.
- **Differentiable solves.** `jax.custom_vjp` (under `jax.jit`) and a PyTorch `autograd.Function` replace backpropagation through iterations with one adjoint solve.

## Related work

- **Greenfeld, Galun, Basri, Yavneh and Kimmel, [Learning to Optimize Multigrid PDE Solvers](https://proceedings.mlr.press/v97/greenfeld19a.html), ICML 2019.** Learns geometric-multigrid prolongators for structured 2D diffusion stencils with an unsupervised loss on the two-grid cycle. This repo uses the same idea of training through the cycle, but on unstructured algebraic aggregates and cut cells.
- **Luz, Galun, Maron, Basri and Yavneh, [Learning Algebraic Multigrid Using Graph Neural Networks](https://proceedings.mlr.press/v119/luz20a.html), ICML 2020.** The closest prior work: a message-passing GNN predicts the nonzeros of the prolongator on the sparsity pattern of classical AMG, trained without reference solutions on a two-grid objective. The model here is simpler (per-edge MLPs, no message passing) and differs in what it guarantees, listed below.
- **Taghibakhshi, MacLachlan, Olson and West, [Optimization-Based Algebraic Multigrid Coarsening Using Reinforcement Learning](https://arxiv.org/abs/2106.01854), NeurIPS 2021.** Learns the coarse-grid selection with reinforcement learning: a graph-convolutional agent trained on small planar graphs, then applied to larger unstructured ones. That is complementary to this repo, which keeps fixed geometric 4x4 aggregates and learns only the interpolation weights and the smoother.
- **Learned smoothers and preconditioners.** Huang, Li and Xi, [Learning Optimal Multigrid Smoothers via Neural Networks](https://doi.org/10.1137/21M1430030), SIAM J. Sci. Comput. 45(3), 2023, learn convolutional smoothers for stencils such as the rotated anisotropic Laplacian. Li, Chen, Du and Matusik, [Learning Preconditioners for Conjugate Gradient PDE Solvers](https://proceedings.mlr.press/v202/li23e.html), ICML 2023, predict an SPD-by-construction factorized preconditioner with a GNN. The learned smoother here is a symmetric SPAI on the sparsity of $A$, applied with one SpMV.

What this repo adds, relative to that work:

1. **Structure preserved for every network output, not only after training.** An exact zero-row-sum projection gives $P_\theta \mathbf{1} = \mathbf{1}$ to round-off. The Galerkin operator $P_\theta^\top A P_\theta$ is symmetric, and the smoother is SPD by a Gershgorin bound, so the cycle is a valid SPD preconditioner for CG even for an untrained or badly trained network.
2. **Cut-cell slivers.** Polynomial-preserving aggregation of small cells before the solver sees them (cut-cell volume fractions down to $10^{-5}$). None of the papers above treats embedded-boundary slivers.
3. **Zero-shot mesh transfer** from $24^2$-$28^2$ training grids to $224^2$ with no retraining. See [Comparison with PyAMG](#comparison-with-pyamg) for how this compares with a tuned classical solver.
4. **An NVIDIA Warp GPU solve path** with zero-copy PyTorch interop, and implicit adjoints in JAX and PyTorch.

The method is not new in kind: it is a learned correction to smoothed aggregation, close in spirit to Luz et al. The contribution is the guarantees and the cut-cell setting, not a new learning architecture.

## Limitations and next steps

- **2D only.** All results are on 2D $Q_1$ cut-cell problems.
- **Two learned levels.** Only the finest level is learned. The default path is two-level with a direct coarse solve (dense Cholesky on the GPU, sparse LU on the CPU), whose dense coarse factor grows with the square of the coarse size: 1.1 GB at 448², 29 GB at 1024². The [multilevel preview](#multilevel-solve-on-warpoptimlinear-preview) recurses below the learned level with classical SA and Chebyshev smoothing, and needs a Warp build with `warp.optim.linear.Chebyshev`.
- **Setup cost.** Graph-feature extraction runs in SciPy on the CPU and dominates setup: at $224^2$ the learned setup takes 456 ms against 84 ms for SA, and 392 ms of the 456 is feature extraction. Setup pays off only when one operator is reused across many right-hand sides.
- **Tuned classical AMG is stronger.** With evolution-measure strength, energy-minimization interpolation and symmetric Gauss-Seidel, PyAMG needs 14.1 mean iterations against 19.3, and fewer on all 25 unseen geometries (see [Comparison with PyAMG](#comparison-with-pyamg)). The learned method wins against SA on the same fixed aggregates, and against default PyAMG on anisotropic problems.
- **One consumer GPU.** All timings are from one RTX 5060 Ti in FP64, and the GPU timings are for the solve phase only.
- **No AmgX comparison yet.** The GPU solve is compared with CPU SciPy and PyAMG, not with a GPU AMG library.

Next steps: recursive multilevel hierarchy with the learned components applied per level; 3D cut cells; feature extraction as Warp kernels, so setup stays on the GPU; learning on top of energy-minimization interpolation and evolution strength rather than plain SA; and an AmgX baseline on the same GPU.

## Reproducing

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,baselines]"
make test        # 19 tests: conservation, MMS order, partition of unity, SPD smoother, FD gradients, Warp parity, multilevel Warp V-cycle, PyAMG smoke test
make verify      # end-to-end check, under ten seconds on one GPU
make benchmark   # retrains (31 s) and writes results/benchmark_results.json
make ablation    # setup timings and prolongator/smoother ablation, results/setup_and_ablation.json
make pyamg       # PyAMG baseline (needs the [baselines] extra), results/pyamg_baseline.json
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
| Benchmark, PyAMG baseline, verification, figures | [`scripts/`](scripts/) |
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
