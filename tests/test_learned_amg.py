"""Tests for structure-preserving learned prolongation P_theta and solver-in-the-loop training."""

import numpy as np

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem
from learned_cutcell_amg.learned_amg import (
    StructurePreservingAMGNet,
    extract_prolongator_graph,
    learned_two_level_preconditioner,
    train_learned_amg,
)
from learned_cutcell_amg.solvers import (
    build_classical_aggregates,
    build_classical_prolongation,
    pcg_solve,
    two_level_amg_preconditioner,
)


def test_exact_partition_of_unity_and_spd_galerkin():
    prob = assemble_cutcell_problem(
        nx=18,
        geometry=CutGeometry("circle", (0.52, 0.48, 0.2)),
        anisotropy=25.0,
        angle=0.6,
        contrast=4.0,
    )
    model = StructurePreservingAMGNet().double()
    g = extract_prolongator_graph(prob, coarsen_factor=4, smooth_passes=2)
    P, M_spai, _ = model.export_operators_scipy(g, prob.A)

    # 1. Exact partition of unity on every row: P @ 1 == 1 to machine precision
    row_sums = np.asarray(P.sum(axis=1)).ravel()
    assert np.max(np.abs(row_sums - 1.0)) < 1e-14

    # 2. Exact SPD Galerkin coarse operator A_c = P^T A P
    A_c = (P.T @ prob.A @ P).toarray()
    assert np.max(np.abs(A_c - A_c.T)) < 1e-13
    min_eig = float(np.linalg.eigvalsh(A_c)[0])
    assert min_eig > 0.0

    # 3. Exact Gershgorin SPD guarantee on Neural SPAI-1 smoother:
    #    D^{1/2} M_spai D^{1/2} has unit diagonal and eigenvalues in [0.15, 1.85]
    d_sqrt = np.sqrt(prob.A.diagonal())
    S_tilde = (d_sqrt[:, None] * M_spai.toarray()) * d_sqrt[None, :]
    assert np.max(np.abs(S_tilde - S_tilde.T)) < 1e-14
    eigs_s = np.linalg.eigvalsh(S_tilde)
    assert eigs_s[0] >= 0.149
    assert eigs_s[-1] <= 1.851


def test_solver_in_the_loop_training_improves_convergence():
    train_probs = [
        assemble_cutcell_problem(
            nx=16,
            geometry=CutGeometry("circle", (0.5, 0.5, 0.18)),
            anisotropy=30.0,
            angle=ang,
            contrast=3.0,
            hetero_seed=i,
        )
        for i, ang in enumerate([0.2, 0.8, 1.3])
    ]
    model, losses = train_learned_amg(
        train_probs, epochs=35, unroll_k=3, batch_vectors=12, lr=4e-3, coarsen_factor=4, smooth_passes=2, device="cpu", seed=7, verbose=False
    )
    assert losses[-1] < losses[0]

    # Evaluate on unseen cut geometry & larger grid
    test_prob = assemble_cutcell_problem(
        nx=28,
        geometry=CutGeometry("ellipse", (0.48, 0.52, 0.20, 0.12, 0.5)),
        anisotropy=30.0,
        angle=0.55,
        contrast=3.0,
        hetero_seed=99,
    )
    _, _, P0 = build_classical_aggregates(test_prob.grid_ij, coarsen_factor=4)
    P_ua = build_classical_prolongation(test_prob.A, P0, method="ua")
    pre_ua, _ = two_level_amg_preconditioner(test_prob.A, P_ua, smoother="jacobi", nu=1)
    res_ua = pcg_solve(test_prob.A, test_prob.b, precond=pre_ua, rtol=1e-10, maxiter=200)

    pre_ai, P_ai, _, _, _ = learned_two_level_preconditioner(test_prob, model, coarsen_factor=4, smooth_passes=2)
    res_ai = pcg_solve(test_prob.A, test_prob.b, precond=pre_ai, rtol=1e-10, maxiter=200)

    # Verify partition of unity still holds after training
    assert np.max(np.abs(np.asarray(P_ai.sum(axis=1)).ravel() - 1.0)) < 1e-14
    assert res_ai.converged
    assert res_ai.iterations < res_ua.iterations
