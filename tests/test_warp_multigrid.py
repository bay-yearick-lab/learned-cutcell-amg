"""Multilevel learned AMG on warp.optim.linear (warp_multigrid.py)."""

import numpy as np
import pytest
import scipy.sparse as sp
import warp as wp

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem
from learned_cutcell_amg.learned_amg import StructurePreservingAMGNet, extract_prolongator_graph
from learned_cutcell_amg.solvers import pcg_solve
from learned_cutcell_amg.warp_kernels import ensure_warp_init
from learned_cutcell_amg import warp_multigrid as wm


def _setup(nx=40):
    ensure_warp_init()
    dev = "cuda:0" if wp.is_cuda_available() else "cpu"
    prob = assemble_cutcell_problem(nx=nx, geometry=CutGeometry("oblique", (0.3, 0.15)), anisotropy=15.0, angle=0.4)
    model = StructurePreservingAMGNet().double()
    g = extract_prolongator_graph(prob, coarsen_factor=4, smooth_passes=2)
    P, M_spai, poly = model.export_operators_scipy(g, prob.A.tocsr())
    H = wm.build_hierarchy(prob.A.tocsr(), P, wm.aggregate_positions(prob.grid_ij, 4), max_coarse=20)
    return dev, prob, H, wm.learned_fine_smoother(M_spai, poly)


def _host_vcycle(dev, H, fine, coarse):
    """Assemble the V-cycle operator densely by applying it to unit vectors."""
    M = wm.WarpVCycle(H, fine, coarse, device=dev)
    n = H.A[0].shape[0]
    out = np.zeros((n, n))
    e = wp.zeros(n, dtype=wp.float64, device=dev)
    z = wp.zeros(n, dtype=wp.float64, device=dev)
    for i in range(n):
        v = np.zeros(n)
        v[i] = 1.0
        e.assign(v)
        M.matvec(e, z, z, 1.0, 0.0)
        out[:, i] = z.numpy()
    return out


def test_hierarchy_is_multilevel_and_galerkin():
    _, prob, H, _ = _setup()
    assert len(H.A) >= 3
    for l, P in enumerate(H.P):
        Ac = (P.T @ H.A[l] @ P).toarray()
        assert np.allclose(0.5 * (Ac + Ac.T), H.A[l + 1].toarray(), atol=1e-12)


def test_multilevel_jacobi_vcycle_is_spd_and_converges():
    dev, prob, H, fine = _setup()
    B = _host_vcycle(dev, H, fine, wm.jacobi_smoother(2, 2.0 / 3.0))
    assert np.abs(B - B.T).max() < 1e-10 * np.abs(B).max()
    assert np.linalg.eigvalsh(0.5 * (B + B.T)).min() > 0.0
    res = wm.WarpCG(H.A[0], wm.WarpVCycle(H, fine, wm.jacobi_smoother(2, 2.0 / 3.0), device=dev), device=dev).solve(prob.b)
    assert res.rel_residual < 1e-9 and res.iterations < 60


@pytest.mark.skipif(wm.Chebyshev is None, reason="needs warp.optim.linear.Chebyshev (NVIDIA/warp#2513)")
def test_multilevel_chebyshev_vcycle_is_spd_and_matches_cpu():
    dev, prob, H, fine = _setup()
    coarse = wm.chebyshev_smoother(2)
    B = _host_vcycle(dev, H, fine, coarse)
    assert np.abs(B - B.T).max() < 1e-10 * np.abs(B).max()
    assert np.linalg.eigvalsh(0.5 * (B + B.T)).min() > 0.0
    res = wm.WarpCG(H.A[0], wm.WarpVCycle(H, fine, coarse, device=dev), device=dev).solve(prob.b)
    ref = pcg_solve(prob.A, prob.b, precond=lambda r: B @ r, rtol=1e-10, maxiter=200)
    assert res.rel_residual < 1e-9
    assert abs(res.iterations - ref.iterations) <= 1
