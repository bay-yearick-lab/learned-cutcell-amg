"""Smoke test for the external PyAMG baseline used in scripts/pyamg_baseline.py."""

import numpy as np
import pytest

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem
from learned_cutcell_amg.solvers import pcg_solve

pyamg = pytest.importorskip("pyamg")


@pytest.mark.parametrize("strength,smooth", [("symmetric", "jacobi"), ("evolution", "energy")])
def test_pyamg_sa_preconditions_cutcell_system(strength, smooth):
    prob = assemble_cutcell_problem(
        nx=24, geometry=CutGeometry("ellipse", (0.48, 0.52, 0.21, 0.13, 0.6)), anisotropy=50.0, angle=0.75,
        contrast=4.0, hetero_seed=202, force_sliver_alpha=1e-5,
    )
    A = prob.A.tocsr()
    np.random.seed(0)
    ml = pyamg.smoothed_aggregation_solver(
        A.copy(), strength=strength, smooth=smooth,
        presmoother=("gauss_seidel", {"sweep": "symmetric"}), postsmoother=("gauss_seidel", {"sweep": "symmetric"}),
    )
    M = ml.aspreconditioner(cycle="V")

    # Symmetric V-cycle: <M x, y> == <x, M y>, as PCG requires
    rng = np.random.default_rng(3)
    x, y = rng.standard_normal(A.shape[0]), rng.standard_normal(A.shape[0])
    assert abs(np.dot(M @ x, y) - np.dot(x, M @ y)) < 1e-10 * np.linalg.norm(x) * np.linalg.norm(y)

    plain = pcg_solve(A, prob.b, rtol=1e-10, maxiter=2000)
    res = pcg_solve(A, prob.b, precond=M.matvec, rtol=1e-10, maxiter=200)
    assert res.converged and res.rel_residual <= 1e-10
    assert res.iterations < plain.iterations / 3
