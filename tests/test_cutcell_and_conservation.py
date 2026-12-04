"""Mathematical invariant tests for cut-cell discretization and polynomial-preserving aggregation."""

import numpy as np
import pytest

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem
from learned_cutcell_amg.solvers import pcg_solve


@pytest.mark.parametrize(
    "geom",
    [
        CutGeometry("oblique", (0.35, 0.18)),
        CutGeometry("circle", (0.52, 0.48, 0.21)),
        CutGeometry("ellipse", (0.48, 0.52, 0.22, 0.13, 0.6)),
        CutGeometry("wavy", (0.78, 0.08, 2.0, 0.3)),
    ],
)
def test_aggregation_polynomial_preservation_and_conservation(geom):
    prob = assemble_cutcell_problem(
        nx=20, geometry=geom, anisotropy=15.0, angle=0.5, force_sliver_alpha=1e-5
    )
    # 1. Exact constant & linear polynomial preservation of E
    ones_agg = np.ones(prob.E.shape[1])
    ones_raw = prob.E @ ones_agg
    assert np.max(np.abs(ones_raw - 1.0)) < 1e-14

    x_err = np.max(np.abs(prob.E @ prob.coords[:, 0] - prob.raw_coords[:, 0]))
    y_err = np.max(np.abs(prob.E @ prob.coords[:, 1] - prob.raw_coords[:, 1]))
    assert x_err < 1e-13
    assert y_err < 1e-13

    # 2. Exact discrete flux conservation: A_neumann @ 1 == 0 and 1^T A_neumann == 0
    cons_res = np.linalg.norm(prob.A_neumann @ ones_agg, ord=np.inf) / np.linalg.norm(
        prob.A_neumann.diagonal(), ord=np.inf
    )
    assert cons_res < 1e-14

    # 3. Symmetry and positive definiteness of aggregated system A
    sym_err = (prob.A - prob.A.T).max()
    assert abs(sym_err) < 1e-14
    res = pcg_solve(prob.A, prob.b, rtol=1e-10, maxiter=400)
    assert res.converged
    assert res.rel_residual <= 1e-10


def test_sliver_conditioning_relief():
    geom = CutGeometry("oblique", (0.28, 0.17))
    prob = assemble_cutcell_problem(nx=14, geometry=geom, anisotropy=1.0, force_sliver_alpha=1e-5)
    assert prob.min_sliver_alpha <= 1e-5 + 1e-12
    eigs_raw = np.linalg.eigvalsh(prob.M_raw.toarray())
    eigs_agg = np.linalg.eigvalsh(prob.M.toarray())
    cond_raw = eigs_raw[-1] / max(eigs_raw[0], 1e-30)
    cond_agg = eigs_agg[-1] / max(eigs_agg[0], 1e-30)
    assert cond_agg < 500.0
    if prob.n_sliver_nodes > 0:
        assert cond_raw > 10.0 * cond_agg


def test_mms_second_order_convergence():
    """Verify O(h^2) L2 accuracy on an embedded-boundary domain via manufactured solution."""
    # u(x, y) = sin(pi x) sin(pi y), -Delta u = 2 pi^2 sin(pi x) sin(pi y)
    # Use full domain + oblique cut with exact Neumann flux = 0 along x = y (theta=-pi/4, offset=0)!
    # On x - y = 0, normal is (1, -1)/sqrt(2), grad u . n = pi*(cos(pi x)sin(pi y) - sin(pi x)cos(pi y))/sqrt(2) = 0!
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    rhs_ex = lambda x, y: 2.0 * (np.pi ** 2) * np.sin(np.pi * x) * np.sin(np.pi * y)
    geom = CutGeometry("oblique", (-np.pi / 4.0, 0.0))

    errs = []
    hs = []
    for nx in (12, 24, 48):
        prob = assemble_cutcell_problem(
            nx=nx,
            geometry=geom,
            anisotropy=1.0,
            angle=0.0,
            dirichlet_bc="mms",
            rhs_fn=rhs_ex,
            u_exact_fn=u_ex,
        )
        res = pcg_solve(prob.A, prob.b, rtol=1e-12, maxiter=600)
        assert res.converged
        e = res.x - prob.u_exact
        l2_err = float(np.sqrt(max(e @ (prob.M @ e), 0.0)))
        errs.append(l2_err)
        hs.append(prob.h)

    order_1 = np.log(errs[0] / errs[1]) / np.log(hs[0] / hs[1])
    order_2 = np.log(errs[1] / errs[2]) / np.log(hs[1] / hs[2])
    assert order_1 > 1.85
    assert order_2 > 1.90
