"""Multilevel learned AMG on warp.optim.linear, and a coarse-smoother swap with everything else fixed.

For each grid the learned fine level (P_theta, learned SPAI smoother with its learned weights)
and the recursive SA hierarchy below it are built once. Then only the smoother on levels 1 and
below changes: damped Jacobi, FSAI, or warp.optim.linear.Chebyshev. The V-cycle code, the CG
(warp.optim.linear.cg, one CUDA graph, device-side stopping test, x0 = 0, ||r|| / ||b|| <= 1e-10),
the right-hand side and the smoothing cost (k SpMVs with A_l per post-smoothing, k - 1 per
pre-smoothing from zero) are identical. FSAI also applies G and G^T in each step.

For reference it also runs the repo's existing two-level GPU solver (warp_kernels.py: dense
coarse Cholesky, PCG driven from PyTorch) where it fits in memory.

Needs a Warp build with warp.optim.linear.Chebyshev (NVIDIA/warp#2513):
    PYTHONPATH=/path/to/warp:src .venv/bin/python scripts/warp_multilevel.py
Writes results/warp_multilevel.json.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import warp as wp

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem
from learned_cutcell_amg.learned_amg import StructurePreservingAMGNet, extract_prolongator_graph
from learned_cutcell_amg.warp_multigrid import (
    Hierarchy,
    WarpCG,
    WarpVCycle,
    aggregate_positions,
    build_hierarchy,
    chebyshev_smoother,
    fsai_smoother,
    jacobi_smoother,
    learned_fine_smoother,
)

ROOT = Path(__file__).resolve().parents[1]
COARSEN, PASSES = 4, 2
REPEAT = 7


def problem(nx):
    return assemble_cutcell_problem(
        nx=nx, geometry=CutGeometry("ellipse", (0.48, 0.52, 0.21, 0.13, 0.6)), anisotropy=50.0, angle=0.75,
        contrast=4.0, hetero_seed=202, force_sliver_alpha=1e-5,
    )


def lam_max(A):
    """Largest eigenvalue of D^-1 A (Lanczos on the symmetric scaling); oracle for the Jacobi weight."""
    d = A.diagonal()
    Dh = sp.diags(1.0 / np.sqrt(d))
    B = (Dh @ A @ Dh).tocsr()
    if B.shape[0] <= 2000:
        return float(np.linalg.eigvalsh(B.toarray())[-1])
    return float(spla.eigsh(B, k=1, which="LA", tol=1e-8, return_eigenvectors=False)[0])


_FSAI_W = {}


def fsai_weight(level, A, M, steps=40):
    """1 / (1.1 x power estimate of lambda_max(G^T G A)), so each FSAI step is an A-norm contraction.

    Cached per matrix, so the timed smoother setup in run() counts FSAI(A) only, not this estimate.
    """
    key = (A.shape[0], A.nnz)
    if key in _FSAI_W:
        return _FSAI_W[key]
    rng = np.random.default_rng(7)
    v = wp.array(rng.standard_normal(A.shape[0]), dtype=wp.float64, device=A.device)
    t, w = wp.empty_like(v), wp.empty_like(v)
    lam = 1.0
    for _ in range(steps):
        wp.sparse.bsr_mv(A, v, t, alpha=1.0, beta=0.0)
        M.matvec(t, w, w, 1.0, 0.0)
        vn, wn = v.numpy(), w.numpy()
        lam = float(vn @ wn / (vn @ vn))
        v = wp.array(wn / np.linalg.norm(wn), dtype=wp.float64, device=A.device)
    _FSAI_W[key] = 1.0 / (1.1 * lam)
    return _FSAI_W[key]


def run(H, fine, coarse, b, device, label):
    M = WarpVCycle(H, fine, coarse, device=device)
    solver = WarpCG(H.A[0], M, rtol=1e-10, maxiter=2000, device=device)
    solver.solve(b)  # warm-up and graph capture
    res = [solver.solve(b) for _ in range(REPEAT)]
    t = statistics.median(r.solve_s for r in res)
    r = res[-1]
    # Rebuild the smoothers alone to time their setup (median of 3, after the warm-up above).
    setups = []
    for _ in range(3):
        wp.synchronize_device(device)
        t0 = time.perf_counter()
        [fine(0, M.A[0], H.A[0])] + [coarse(l, M.A[l], H.A[l]) for l in range(1, len(M.A))]
        wp.synchronize_device(device)
        setups.append(time.perf_counter() - t0)
    row = {"variant": label, "iters": r.iterations, "solve_ms": 1e3 * t, "true_rel_res": r.rel_residual,
           "smoother_setup_ms": 1e3 * statistics.median(setups), "converged": r.rel_residual < 1e-9}
    print(f"   {label:34s} iters={r.iterations:4d} solve={row['solve_ms']:8.1f} ms "
          f"smoother setup={row['smoother_setup_ms']:7.2f} ms relres={r.rel_residual:.1e}", flush=True)
    del solver, M
    return row


def old_two_level(prob, P, Ac, M_spai, poly, wdev):
    """The repo's existing GPU path (warp_kernels.py), timed the way train_and_benchmark.py times it."""
    from learned_cutcell_amg.warp_kernels import WarpCSRMatrix, WarpTwoLevelPreconditioner, warp_gpu_pcg_solve

    A_wp = WarpCSRMatrix(prob.A, device=wdev)
    pre = WarpTwoLevelPreconditioner(A_wp, P, Ac, M_spai, poly, device=wdev)
    warp_gpu_pcg_solve(A_wp, prob.b, precond_fn=pre.apply, rtol=1e-10, maxiter=400, warmup=True, check_every=4)
    res = [warp_gpu_pcg_solve(A_wp, prob.b, precond_fn=pre.apply, rtol=1e-10, maxiter=400, check_every=4)
           for _ in range(REPEAT)]
    r = res[-1]
    rel = float(np.linalg.norm(prob.b - prob.A @ r.x) / np.linalg.norm(prob.b))
    row = {"variant": "existing two-level (warp_kernels.py)", "iters": r.iterations,
           "solve_ms": 1e3 * statistics.median(x.wall_time_s for x in res), "true_rel_res": rel,
           "coarse_factor_MB": Ac.shape[0] ** 2 * 8 / 1e6}
    print(f"   {row['variant']:34s} iters={r.iterations:4d} solve={row['solve_ms']:8.1f} ms relres={rel:.1e}", flush=True)
    del pre, A_wp
    torch.cuda.empty_cache()
    return row


def main():
    wp.config.quiet = True
    wp.init()
    device = "cuda:0"
    model = StructurePreservingAMGNet().double()
    model.load_state_dict(torch.load(ROOT / "results/learned_amg.pt", map_location="cpu", weights_only=True))
    model.eval()
    out = {"device": wp.get_device(device).name, "warp": wp.config.version, "grids": []}
    for nx in (224, 448, 1024):
        prob = problem(nx)
        A = prob.A.tocsr()
        t0 = time.perf_counter()
        g = extract_prolongator_graph(prob, coarsen_factor=COARSEN, smooth_passes=PASSES)
        P, M_spai, poly = model.export_operators_scipy(g, A)
        learned_s = time.perf_counter() - t0
        H = build_hierarchy(A, P, aggregate_positions(prob.grid_ij, COARSEN), max_coarse=1000)
        lam = [lam_max(a) for a in H.A[:-1]]
        grid = {"nx": nx, "n": int(A.shape[0]), "sizes": H.sizes, "operator_complexity": H.operator_complexity(),
                "learned_setup_s": learned_s, "hierarchy_setup_s": H.setup_s, "lam_max": lam,
                "two_level_coarse": int(P.shape[1]), "two_level_dense_MB": P.shape[1] ** 2 * 8 / 1e6, "rows": []}
        print(f"== {nx}^2: n={A.shape[0]} levels={H.sizes} OC={H.operator_complexity():.3f} "
              f"two-level dense coarse would be {grid['two_level_dense_MB']:.0f} MB, lam_max={np.round(lam, 3).tolist()}",
              flush=True)
        fine = learned_fine_smoother(M_spai, poly)
        b = prob.b

        if grid["two_level_dense_MB"] < 4000:
            grid["rows"].append(old_two_level(prob, P, (P.T @ A @ P).tocsr(), M_spai, poly, device))
            H2 = Hierarchy([A, (0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T)).tocsr()], [P])
            grid["rows"].append(run(H2, fine, None, b, device, "two-level, warp.optim.linear.cg"))

        for k in (2, 4):
            variants = {
                f"jacobi w=2/3, k={k}": jacobi_smoother(k, 2.0 / 3.0),
                f"jacobi w=4/(3 lam_max), k={k}": jacobi_smoother(k, lambda l, Ah: 4.0 / (3.0 * lam[l])),
                f"fsai, k={k}": fsai_smoother(k, fsai_weight),
                f"chebyshev, degree {k}": chebyshev_smoother(k),
            }
            for label, coarse in variants.items():
                grid["rows"].append(run(H, fine, coarse, b, device, "multilevel, coarse " + label))
        out["grids"].append(grid)
        (ROOT / "results/warp_multilevel.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
