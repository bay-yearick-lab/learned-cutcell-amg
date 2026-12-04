"""Tests for Hybrid FNO+Krylov refinement and Online Residual-History Solver Controller."""

import numpy as np

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem
from learned_cutcell_amg.hybrid_control import (
    OnlineSolverController,
    predict_fno_warmstart,
    train_fno_warmstarter,
)
from learned_cutcell_amg.learned_amg import StructurePreservingAMGNet, learned_two_level_preconditioner
from learned_cutcell_amg.solvers import pcg_solve


def test_hybrid_fno_warmstart_reduces_iterations_and_preserves_accuracy():
    probs = [
        assemble_cutcell_problem(
            nx=16, geometry=CutGeometry("circle", (0.5, 0.5, 0.18)), anisotropy=10.0, angle=0.3 + 0.1 * i
        )
        for i in range(4)
    ]
    fno = train_fno_warmstarter(probs, epochs=50, lr=4e-3, device="cpu", seed=0)
    amg = StructurePreservingAMGNet().double()

    test_prob = assemble_cutcell_problem(
        nx=16, geometry=CutGeometry("circle", (0.5, 0.5, 0.18)), anisotropy=10.0, angle=0.45
    )
    pre, _, _, _, _ = learned_two_level_preconditioner(test_prob, amg, device="cpu")
    res_cold = pcg_solve(test_prob.A, test_prob.b, precond=pre, rtol=1e-10, maxiter=200)

    x0 = predict_fno_warmstart(fno, test_prob, test_prob.b, device="cpu")
    res_hybrid = pcg_solve(test_prob.A, test_prob.b, precond=pre, x0=x0, rtol=1e-10, maxiter=200)

    assert res_hybrid.converged
    assert res_hybrid.rel_residual <= 1e-10
    assert res_hybrid.iterations <= res_cold.iterations
    assert np.linalg.norm(res_hybrid.x - res_cold.x) / np.linalg.norm(res_cold.x) < 1e-9


def test_online_controller_zero_failures_across_mixed_stiffness():
    amg = StructurePreservingAMGNet().double()
    ctrl = OnlineSolverController(amg_model=amg)

    cases = [
        assemble_cutcell_problem(nx=12, geometry=CutGeometry("full"), anisotropy=1.0),
        assemble_cutcell_problem(
            nx=20, geometry=CutGeometry("oblique", (0.35, 0.18)), anisotropy=50.0, angle=0.6, force_sliver_alpha=1e-5
        ),
        assemble_cutcell_problem(
            nx=20, geometry=CutGeometry("ellipse", (0.5, 0.5, 0.22, 0.12, 0.7)), anisotropy=40.0, angle=1.1, contrast=5.0
        ),
    ]
    for prob in cases:
        dec = ctrl.solve(prob, rtol=1e-10, maxiter=250)
        assert dec.result.converged
        assert dec.result.rel_residual <= 1e-10
