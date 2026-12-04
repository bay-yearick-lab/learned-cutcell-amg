"""Setup cost and prolongator/smoother ablation on the mesh-scaling problem.

Writes results/setup_and_ablation.json. Usage:
    PYTHONPATH=src .venv/bin/python scripts/setup_and_ablation.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla
import torch

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem
from learned_cutcell_amg.learned_amg import (
    StructurePreservingAMGNet,
    build_base_sa_prolongator,
    extract_prolongator_graph,
)
from learned_cutcell_amg.solvers import build_classical_aggregates, pcg_solve, two_level_amg_preconditioner

ROOT = Path(__file__).resolve().parents[1]
COARSEN, PASSES = 4, 2


def problem(nx: int):
    return assemble_cutcell_problem(
        nx=nx, geometry=CutGeometry("ellipse", (0.48, 0.52, 0.21, 0.13, 0.6)), anisotropy=50.0, angle=0.75,
        contrast=4.0, hetero_seed=202, force_sliver_alpha=1e-5,
    )


def two_level(A, P, smooth_apply, weights):
    """Symmetric two-level cycle with an arbitrary smoother operator S (x += w S (b - A x))."""
    Pt = P.T.tocsr()
    Ac = (Pt @ A @ P).tocsc()
    Ac = 0.5 * (Ac + Ac.T)
    solve = spla.factorized(Ac)

    def apply(rhs):
        x = np.zeros_like(rhs)
        for w in weights:
            x = x + w * smooth_apply(rhs - A @ x)
        x = x + P @ solve(Pt @ (rhs - A @ x))
        for w in weights[::-1]:
            x = x + w * smooth_apply(rhs - A @ x)
        return x

    return apply


def main() -> None:
    model = StructurePreservingAMGNet().double()
    model.load_state_dict(torch.load(ROOT / "results/learned_amg.pt", map_location="cpu", weights_only=True))
    model.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev)
    out = {"setup": [], "ablation": {}, "inference_device": dev}

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    warm = problem(32)
    model.export_operators_scipy(extract_prolongator_graph(warm, coarsen_factor=COARSEN, smooth_passes=PASSES), warm.A.tocsr())
    sync()

    for nx in (48, 64, 96, 128, 192, 224):
        prob = problem(nx)
        A = prob.A.tocsr()

        ts = {"sa": [], "graph": [], "infer": [], "galerkin": []}
        for _ in range(3):  # best of three per component
            t0 = time.perf_counter()
            _, _, P0 = build_classical_aggregates(prob.grid_ij, coarsen_factor=COARSEN)
            P_sa, _ = build_base_sa_prolongator(A, P0, prob.dof_is_dirichlet, smooth_passes=1)
            two_level_amg_preconditioner(A, P_sa, smoother="chebyshev", nu=2)
            ts["sa"].append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            g = extract_prolongator_graph(prob, coarsen_factor=COARSEN, smooth_passes=PASSES)
            ts["graph"].append(time.perf_counter() - t0)
            t1 = time.perf_counter()
            P_ai, M, poly = model.export_operators_scipy(g, A)
            sync()
            ts["infer"].append(time.perf_counter() - t1)
            t1 = time.perf_counter()
            Ac = (P_ai.T @ A @ P_ai).tocsc()
            spla.factorized(0.5 * (Ac + Ac.T))
            ts["galerkin"].append(time.perf_counter() - t1)
        t_sa, t_graph, t_infer, t_galerkin = (min(ts[k]) for k in ("sa", "graph", "infer", "galerkin"))
        t_ai = t_graph + t_infer + t_galerkin
        row = {"nx": nx, "n_dof": int(A.shape[0]), "sa_setup_ms": 1e3 * t_sa, "ai_setup_ms": 1e3 * t_ai,
               "ai_graph_ms": 1e3 * t_graph, "ai_inference_ms": 1e3 * t_infer, "ai_galerkin_ms": 1e3 * t_galerkin}
        out["setup"].append(row)
        print(row)

        if nx in (96, 224):
            P_sa2, _ = build_base_sa_prolongator(A, P0, prob.dof_is_dirichlet, smooth_passes=PASSES)
            inv_d = 1.0 / A.diagonal()
            from learned_cutcell_amg.solvers import estimate_spectral_radius

            rho = estimate_spectral_radius(A, inv_d)
            lmax, lmin = 1.05 * rho, 0.105 * rho
            k = np.arange(1, 3)
            w_cheb = 1.0 / (0.5 * (lmax + lmin) + 0.5 * (lmax - lmin) * np.cos((2 * k - 1) * np.pi / 4))
            jac = (lambda r: inv_d * r, w_cheb)
            spai = (lambda r: M @ r, np.asarray(poly))
            combos = {
                "sa1_jacobi": (P_sa, jac), "sa2_jacobi": (P_sa2, jac), "learned_P_jacobi": (P_ai, jac),
                "sa1_learned_S": (P_sa, spai), "sa2_learned_S": (P_sa2, spai), "learned_P_learned_S": (P_ai, spai),
            }
            ab = {}
            for name, (P, (S, w)) in combos.items():
                res = pcg_solve(A, prob.b, precond=two_level(A, P.tocsr(), S, w), rtol=1e-10, maxiter=500)
                ab[name] = res.iterations
            out["ablation"][str(nx)] = ab
            print(nx, ab)

    (ROOT / "results/setup_and_ablation.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
