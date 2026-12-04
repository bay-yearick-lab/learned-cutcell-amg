"""Two-minute end-to-end verification of mathematical invariants and solver metrics."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import warp as wp

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem
from learned_cutcell_amg.implicit_diff import run_jax_inverse_design
from learned_cutcell_amg.learned_amg import (
    learned_two_level_preconditioner,
    train_learned_amg,
)
from learned_cutcell_amg.solvers import (
    build_classical_aggregates,
    build_classical_prolongation,
    pcg_solve,
    two_level_amg_preconditioner,
)
from learned_cutcell_amg.warp_kernels import (
    WarpCSRMatrix,
    WarpTwoLevelPreconditioner,
    ensure_warp_init,
    warp_gpu_pcg_solve,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=== learned-cutcell-amg verification ===")
    print(f"Device: {args.device} (CUDA available: {torch.cuda.is_available()})")

    # 1. Cut-cell aggregation, conservation & sliver conditioning
    prob_sliv = assemble_cutcell_problem(
        nx=16, geometry=CutGeometry("oblique", (0.28, 0.17)), anisotropy=1.0, force_sliver_alpha=1e-5
    )
    ones = np.ones(prob_sliv.A_neumann.shape[0])
    cons_res = float(
        np.linalg.norm(prob_sliv.A_neumann @ ones, ord=np.inf)
        / np.linalg.norm(prob_sliv.A_neumann.diagonal(), ord=np.inf)
    )
    e_raw = np.linalg.eigvalsh(prob_sliv.M_raw.toarray())
    e_agg = np.linalg.eigvalsh(prob_sliv.M.toarray())
    cond_raw = float(e_raw[-1] / max(e_raw[0], 1e-30))
    cond_agg = float(e_agg[-1] / max(e_agg[0], 1e-30))
    print(f"1. Cut-cell conservation residual : {cons_res:.2e}")
    print(f"   Mass cond (sliver 1e-5)        : aggregated={cond_agg:.2f}, unaggregated={cond_raw:.2e}")
    assert cons_res < 1e-14

    # 2. Solver-in-the-loop training + unseen rotated anisotropic cut-cell evaluation
    train_probs = [
        assemble_cutcell_problem(
            nx=18,
            geometry=CutGeometry("circle", (0.5, 0.5, 0.19)),
            anisotropy=40.0,
            angle=ang,
            contrast=4.0,
            hetero_seed=i,
        )
        for i, ang in enumerate([0.15, 0.65, 1.15, 1.45])
    ]
    epochs = 30 if args.fast else 80
    model, losses = train_learned_amg(
        train_probs, epochs=epochs, unroll_k=4, batch_vectors=12, lr=4e-3, coarsen_factor=4, smooth_passes=2, device=args.device, verbose=False
    )

    test_prob = assemble_cutcell_problem(
        nx=40,
        geometry=CutGeometry("ellipse", (0.48, 0.52, 0.21, 0.13, 0.55)),
        anisotropy=40.0,
        angle=0.85,
        contrast=4.0,
        hetero_seed=77,
        force_sliver_alpha=1e-5,
    )
    inv_d = np.where(test_prob.A.diagonal() > 1e-30, 1.0 / test_prob.A.diagonal(), 0.0)
    res_jac = pcg_solve(test_prob.A, test_prob.b, precond=lambda r: inv_d * r, rtol=1e-10, maxiter=800)

    _, _, P0 = build_classical_aggregates(test_prob.grid_ij, coarsen_factor=4)
    P_ua = build_classical_prolongation(test_prob.A, P0, method="ua")
    pre_ua, _ = two_level_amg_preconditioner(test_prob.A, P_ua, smoother="jacobi", nu=1)
    res_ua = pcg_solve(test_prob.A, test_prob.b, precond=pre_ua, rtol=1e-10, maxiter=300)

    P_sa = build_classical_prolongation(test_prob.A, P0, method="sa", dof_is_dirichlet=test_prob.dof_is_dirichlet)
    pre_sa, _ = two_level_amg_preconditioner(test_prob.A, P_sa, smoother="chebyshev", nu=2)
    res_sa = pcg_solve(test_prob.A, test_prob.b, precond=pre_sa, rtol=1e-10, maxiter=300)

    pre_ai, P_ai, A_c_ai, w_diag, poly = learned_two_level_preconditioner(test_prob, model, coarsen_factor=4, smooth_passes=2)
    res_ai = pcg_solve(test_prob.A, test_prob.b, precond=pre_ai, rtol=1e-10, maxiter=300)
    pu_err = float(np.max(np.abs(np.asarray(P_ai.sum(axis=1)).ravel() - 1.0)))

    print(f"2. Unseen ellipse cut (anisotropy=40, sliver=1e-5, n={test_prob.A.shape[0]}):")
    print(f"   Jacobi-PCG       : {res_jac.iterations:3d} iters (rel={res_jac.rel_residual:.2e})")
    print(f"   Classical UA-AMG : {res_ua.iterations:3d} iters (rel={res_ua.rel_residual:.2e})")
    print(f"   Classical SA-AMG : {res_sa.iterations:3d} iters (rel={res_sa.rel_residual:.2e})")
    print(f"   Learned AI-AMG   : {res_ai.iterations:3d} iters (rel={res_ai.rel_residual:.2e}, PU err={pu_err:.1e})")
    assert pu_err < 1e-14
    assert res_ai.converged

    # 3. NVIDIA Warp GPU kernel parity
    ensure_warp_init()
    wdev = "cuda:0" if (args.device == "cuda" and wp.is_cuda_available()) else "cpu"
    A_wp = WarpCSRMatrix(test_prob.A, device=wdev)
    pre_wp = WarpTwoLevelPreconditioner(A_wp, P_ai, A_c_ai, w_diag, poly, device=wdev)
    res_wp = warp_gpu_pcg_solve(A_wp, test_prob.b, precond_fn=pre_wp.apply, rtol=1e-10, maxiter=300, warmup=True)
    diff = float(np.linalg.norm(res_wp.x - res_ai.x) / np.linalg.norm(res_ai.x))
    print(f"3. NVIDIA Warp ({wdev}): {res_wp.iterations} iters, {res_wp.wall_time_s*1e3:.2f} ms, CPU parity={diff:.2e}")
    assert diff < 1e-9

    # 4. JAX custom_vjp implicit differentiation inverse design
    inv_prob = assemble_cutcell_problem(nx=12, geometry=CutGeometry("circle", (0.5, 0.5, 0.18)), anisotropy=1.0)
    inv_res = run_jax_inverse_design(inv_prob, n_steps=30 if args.fast else 60)
    print(
        f"4. JAX custom_vjp inverse design: FD grad rel err={inv_res.implicit_grad_rel_err:.2e}, "
        f"state L2 err={inv_res.rel_l2_state_error:.3e}"
    )
    assert inv_res.implicit_grad_rel_err < 1e-6

    print(f"\nAll verification checks passed in {time.perf_counter() - t0:.1f} s.")


if __name__ == "__main__":
    main()
