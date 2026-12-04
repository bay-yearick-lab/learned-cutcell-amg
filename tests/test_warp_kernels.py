"""Parity and convergence tests for NVIDIA Warp GPU/CPU sparse kernels."""

import numpy as np
import torch
import warp as wp

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem
from learned_cutcell_amg.learned_amg import StructurePreservingAMGNet, learned_two_level_preconditioner
from learned_cutcell_amg.solvers import pcg_solve
from learned_cutcell_amg.warp_kernels import (
    WarpCSRMatrix,
    WarpTwoLevelPreconditioner,
    ensure_warp_init,
    warp_gpu_pcg_solve,
)


def test_warp_csr_spmv_and_fused_smoother_machine_precision():
    ensure_warp_init()
    dev = "cuda:0" if wp.is_cuda_available() else "cpu"
    tdev = torch.device(dev)

    prob = assemble_cutcell_problem(
        nx=18, geometry=CutGeometry("circle", (0.52, 0.48, 0.2)), anisotropy=20.0, angle=0.5
    )
    A_wp = WarpCSRMatrix(prob.A, device=dev)

    rng = np.random.default_rng(7)
    x_np = rng.standard_normal(prob.A.shape[0])
    rhs_np = rng.standard_normal(prob.A.shape[0])
    w_np = 1.0 / np.maximum(prob.A.diagonal(), 1e-30)
    omega = 0.65

    x_t = torch.as_tensor(x_np, dtype=torch.float64, device=tdev)
    rhs_t = torch.as_tensor(rhs_np, dtype=torch.float64, device=tdev)
    w_t = torch.as_tensor(w_np, dtype=torch.float64, device=tdev)

    # 1. CSR SpMV parity vs SciPy
    y_wp = A_wp.matvec_torch(x_t).cpu().numpy()
    y_ref = prob.A @ x_np
    assert np.linalg.norm(y_wp - y_ref) / np.linalg.norm(y_ref) < 1e-13

    # 2. Fused smoother kernel parity vs exact formula
    out_t = torch.empty_like(x_t)
    A_wp.smooth_step_torch(w_t, omega, rhs_t, x_t, out_t)
    sm_wp = out_t.cpu().numpy()
    sm_ref = x_np + omega * w_np * (rhs_np - prob.A @ x_np)
    assert np.linalg.norm(sm_wp - sm_ref) / np.linalg.norm(sm_ref) < 1e-13


def test_warp_two_level_pcg_matches_cpu():
    ensure_warp_init()
    dev = "cuda:0" if wp.is_cuda_available() else "cpu"

    prob = assemble_cutcell_problem(
        nx=20, geometry=CutGeometry("oblique", (0.3, 0.15)), anisotropy=15.0, angle=0.4
    )
    model = StructurePreservingAMGNet().double()
    pre_cpu, P_csr, A_c, w_diag, poly = learned_two_level_preconditioner(prob, model, device="cpu")
    res_cpu = pcg_solve(prob.A, prob.b, precond=pre_cpu, rtol=1e-10, maxiter=200)

    A_wp = WarpCSRMatrix(prob.A, device=dev)
    pre_wp = WarpTwoLevelPreconditioner(A_wp, P_csr, A_c, w_diag, poly, device=dev)
    res_gpu = warp_gpu_pcg_solve(A_wp, prob.b, precond_fn=pre_wp.apply, rtol=1e-10, maxiter=200)

    assert res_cpu.converged and res_gpu.converged
    assert abs(res_cpu.iterations - res_gpu.iterations) <= 1
    assert np.linalg.norm(res_gpu.x - res_cpu.x) / np.linalg.norm(res_cpu.x) < 1e-9
