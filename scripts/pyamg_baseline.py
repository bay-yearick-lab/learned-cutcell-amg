"""External baseline: PyAMG smoothed aggregation as a PCG preconditioner.

Runs pyamg.smoothed_aggregation_solver on the same 25 unseen cut geometries and the same
224^2 mesh-scaling problem used in results/benchmark_results.json, with the same Krylov
method and stopping test (this repo's pcg_solve, x0 = 0, ||r||_2 / ||b||_2 <= 1e-10).
The repo's own SA hierarchies and the learned hierarchy are re-run in the same process so
iteration counts and timings are directly comparable.

Configurations:
  * PyAMG defaults (multilevel, symmetric strength theta = 0, symmetric block Gauss-Seidel)
  * a sweep over strength of connection {symmetric theta in 0, 0.1, 0.25, 0.5; evolution}
    x smoother {symmetric Gauss-Seidel, Jacobi, Chebyshev}
    x prolongator smoothing {Jacobi (SA default), energy minimization}
  * the best sweep configuration restricted to two levels (sparse LU coarse solve)
  * PyAMG SA on this repo's 16:1 aggregates, two levels, so the coarse space matches the learned one

"Best" is the configuration with the fewest mean iterations on the 25 geometries. It is chosen
on the test set itself, which favours PyAMG.

Writes results/pyamg_baseline.json. Usage:
    uv pip install --python .venv/bin/python -e ".[dev,baselines]"
    PYTHONPATH=src .venv/bin/python scripts/pyamg_baseline.py
"""

from __future__ import annotations

import os

# Single-threaded BLAS/OpenMP so CPU timings are not distorted by thread oversubscription.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import pyamg
import scipy
import torch

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem
from learned_cutcell_amg.learned_amg import (
    StructurePreservingAMGNet,
    build_base_sa_prolongator,
    learned_two_level_preconditioner,
)
from learned_cutcell_amg.solvers import build_classical_aggregates, pcg_solve, two_level_amg_preconditioner

ROOT = Path(__file__).resolve().parents[1]
COARSEN, PASSES = 4, 2
RTOL = 1e-10
MAXITER = 500

STRENGTH = {
    "sym0": ("symmetric", {"theta": 0.0}),
    "sym0.1": ("symmetric", {"theta": 0.1}),
    "sym0.25": ("symmetric", {"theta": 0.25}),
    "sym0.5": ("symmetric", {"theta": 0.5}),
    "evolution": ("evolution", {}),
}
SMOOTHER = {
    "sgs": ("gauss_seidel", {"sweep": "symmetric"}),
    "jacobi": ("jacobi", {"omega": 2.0 / 3.0}),
    "chebyshev": ("chebyshev", {"degree": 3}),
}
PSMOOTH = {
    "jacobi": ("jacobi", {"omega": 4.0 / 3.0}),
    "energy": ("energy", {}),
}


def unseen_suite():
    """The 25 unseen geometries of scripts/train_and_benchmark.py (same RNG stream, seed 2026)."""
    rng = np.random.default_rng(2026)
    sliver_ladder = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
    aniso_ladder = [1.0, 10.0, 25.0, 50.0, 100.0]
    for idx in range(25):
        ani = aniso_ladder[idx % 5]
        sliv = sliver_ladder[(idx // 5) % 5]
        ang = float(rng.uniform(0.05, np.pi - 0.05))
        con = float(rng.choice([1.0, 3.0, 6.0]))
        kind_i = idx % 3
        if kind_i == 0:
            geom = CutGeometry("ellipse", (0.5 + rng.uniform(-0.06, 0.06), 0.5 + rng.uniform(-0.06, 0.06), 0.21, 0.13, float(rng.uniform(0, np.pi))))
        elif kind_i == 1:
            geom = CutGeometry("oblique", (float(rng.uniform(-1.2, 1.2)), float(rng.uniform(0.14, 0.22))))
        else:
            geom = CutGeometry("wavy", (float(rng.uniform(0.75, 0.84)), 0.08, 2.0, float(rng.uniform(0, 3.0))))
        prob = assemble_cutcell_problem(
            nx=48, geometry=geom, anisotropy=ani, angle=ang, contrast=con,
            hetero_seed=1000 + idx, force_sliver_alpha=sliv,
        )
        yield idx, dict(anisotropy=ani, angle=ang, contrast=con, geometry=geom.kind), prob


def scaling_problem(nx: int = 224):
    return assemble_cutcell_problem(
        nx=nx, geometry=CutGeometry("ellipse", (0.48, 0.52, 0.21, 0.13, 0.6)), anisotropy=50.0, angle=0.75,
        contrast=4.0, hetero_seed=202, force_sliver_alpha=1e-5,
    )


def pyamg_default(A):
    # PyAMG draws spectral-radius start vectors from the global NumPy RNG and caches the estimates
    # as attributes on the matrix, so every build gets a fixed seed and a fresh copy of A.
    np.random.seed(0)
    return pyamg.smoothed_aggregation_solver(A.copy())


def pyamg_build(A, strength, smoother, psmooth, max_levels=10, aggregate="standard"):
    kw = dict(
        strength=STRENGTH[strength], smooth=PSMOOTH[psmooth],
        presmoother=SMOOTHER[smoother], postsmoother=SMOOTHER[smoother],
        max_levels=max_levels, aggregate=aggregate,
    )
    if max_levels == 2:
        kw["coarse_solver"] = "splu"
    np.random.seed(0)
    return pyamg.smoothed_aggregation_solver(A.copy(), **kw)


def timed(fn, repeats):
    best, out = np.inf, None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


def two_level_complexity(A, Ac):
    return (A.nnz + Ac.nnz) / A.nnz


def run_pyamg(A, b, cfg, repeats=1):
    ml, t_setup = timed(lambda: pyamg_build(A, **cfg), repeats)
    M = ml.aspreconditioner(cycle="V")
    res, t_solve = timed(lambda: pcg_solve(A, b, precond=M.matvec, rtol=RTOL, maxiter=MAXITER), repeats)
    return {
        "iters": res.iterations, "converged": bool(res.converged),
        "setup_ms": 1e3 * t_setup, "solve_ms": 1e3 * t_solve,
        "operator_complexity": float(ml.operator_complexity()), "levels": len(ml.levels),
        "coarsest_n": int(ml.levels[-1].A.shape[0]),
    }


def run_repo(prob, model, repeats=1):
    """Repo SA (1 pass), same-sparsity SA (2 passes) and learned two-level, all CPU solves."""
    A, b = prob.A.tocsr(), prob.b
    out = {}

    def sa(passes):
        _, _, P0 = build_classical_aggregates(prob.grid_ij, coarsen_factor=COARSEN)
        P, _ = build_base_sa_prolongator(A, P0, prob.dof_is_dirichlet, smooth_passes=passes)
        return two_level_amg_preconditioner(A, P, smoother="chebyshev", nu=2)

    for name, passes in (("sa", 1), ("sa2", PASSES)):
        (pre, Ac), t_setup = timed(lambda: sa(passes), repeats)
        res, t_solve = timed(lambda: pcg_solve(A, b, precond=pre, rtol=RTOL, maxiter=MAXITER), repeats)
        out[name] = {"iters": res.iterations, "converged": bool(res.converged), "setup_ms": 1e3 * t_setup,
                     "solve_ms": 1e3 * t_solve, "operator_complexity": two_level_complexity(A, Ac), "levels": 2,
                     "coarsest_n": int(Ac.shape[0])}

    def learned():
        pre, _, Ac, _, _ = learned_two_level_preconditioner(prob, model, coarsen_factor=COARSEN, smooth_passes=PASSES)
        if next(model.parameters()).is_cuda:
            torch.cuda.synchronize()
        return pre, Ac

    (pre, Ac), t_setup = timed(learned, repeats)
    res, t_solve = timed(lambda: pcg_solve(A, b, precond=pre, rtol=RTOL, maxiter=MAXITER), repeats)
    out["learned"] = {"iters": res.iterations, "converged": bool(res.converged), "setup_ms": 1e3 * t_setup,
                      "solve_ms": 1e3 * t_solve, "operator_complexity": two_level_complexity(A, Ac), "levels": 2,
                      "coarsest_n": int(Ac.shape[0])}
    return out


def main() -> None:
    ref = json.loads((ROOT / "results/benchmark_results.json").read_text())
    torch.set_num_threads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = StructurePreservingAMGNet().double()
    model.load_state_dict(torch.load(ROOT / "results/learned_amg.pt", map_location="cpu", weights_only=True))
    model = model.to(dev).eval()

    sweep = [dict(strength=s, smoother=m, psmooth=p) for s, m, p in itertools.product(STRENGTH, SMOOTHER, PSMOOTH)]

    # ---------------- 25 unseen geometries (nx = 48) ----------------
    cases = []
    for idx, meta, prob in unseen_suite():
        r = ref["unseen_25_cases"][idx]
        assert r["n_dof"] == prob.A.shape[0] and abs(r["angle"] - meta["angle"]) < 1e-12, f"case {idx} differs from benchmark"
        A, b = prob.A.tocsr(), prob.b
        row = {"id": idx, "n_dof": int(A.shape[0]), **meta, "sliver_alpha": float(prob.min_sliver_alpha)}
        row.update({k: v for k, v in run_repo(prob, model).items()})

        ml, t_setup = timed(lambda: pyamg_default(A), 1)
        M = ml.aspreconditioner(cycle="V")
        res, t_solve = timed(lambda: pcg_solve(A, b, precond=M.matvec, rtol=RTOL, maxiter=MAXITER), 1)
        row["pyamg_default"] = {"iters": res.iterations, "converged": bool(res.converged),
                                "setup_ms": 1e3 * t_setup, "solve_ms": 1e3 * t_solve,
                                "operator_complexity": float(ml.operator_complexity()), "levels": len(ml.levels)}
        row["pyamg_sweep"] = {}
        for cfg in sweep:
            key = f"{cfg['strength']}|{cfg['smoother']}|{cfg['psmooth']}"
            row["pyamg_sweep"][key] = run_pyamg(A, b, cfg)
        cases.append(row)
        print(f"case {idx:2d}: SA {row['sa']['iters']:2d}  SA2 {row['sa2']['iters']:2d}  learned {row['learned']['iters']:2d}  "
              f"PyAMG default {row['pyamg_default']['iters']:2d}  "
              f"PyAMG sweep min {min(v['iters'] for v in row['pyamg_sweep'].values()):2d}")

    def mean(path):
        vals = []
        for c in cases:
            v = c
            for k in path:
                v = v[k]
            vals.append(v)
        return float(np.mean(vals))

    sweep_means = {
        key: {
            "mean_iters": mean(["pyamg_sweep", key, "iters"]),
            "failures": int(sum(not c["pyamg_sweep"][key]["converged"] for c in cases)),
            "mean_setup_ms": mean(["pyamg_sweep", key, "setup_ms"]),
            "mean_solve_ms": mean(["pyamg_sweep", key, "solve_ms"]),
            "mean_operator_complexity": mean(["pyamg_sweep", key, "operator_complexity"]),
        }
        for key in cases[0]["pyamg_sweep"]
    }
    best_key = min(sweep_means, key=lambda k: (sweep_means[k]["mean_iters"], sweep_means[k]["mean_solve_ms"]))
    best_cfg = dict(zip(("strength", "smoother", "psmooth"), best_key.split("|")))
    # Best configuration whose smoother is pointwise parallel (Jacobi or Chebyshev), as a GPU-friendly reference
    best_parallel_key = min((k for k in sweep_means if k.split("|")[1] in ("jacobi", "chebyshev")),
                            key=lambda k: sweep_means[k]["mean_iters"])

    # Two-level variants on the unseen suite
    two_level_best, two_level_repo_agg = [], []
    for idx, _, prob in unseen_suite():
        A, b = prob.A.tocsr(), prob.b
        two_level_best.append(run_pyamg(A, b, {**best_cfg, "max_levels": 2}))
        agg_id, n_c, P0 = build_classical_aggregates(prob.grid_ij, coarsen_factor=COARSEN)
        two_level_repo_agg.append(run_pyamg(A, b, {**best_cfg, "max_levels": 2,
                                                   "aggregate": ("predefined", {"AggOp": P0.tocsr()})}))

    def summarize(rows):
        return {
            "mean_iters": float(np.mean([r["iters"] for r in rows])),
            "failures": int(sum(not r["converged"] for r in rows)),
            "mean_setup_ms": float(np.mean([r["setup_ms"] for r in rows])) if "setup_ms" in rows[0] else None,
            "mean_solve_ms": float(np.mean([r["solve_ms"] for r in rows])) if "solve_ms" in rows[0] else None,
            "mean_operator_complexity": float(np.mean([r["operator_complexity"] for r in rows])),
        }

    summary = {
        "learned": summarize([c["learned"] for c in cases]),
        "repo_sa_same_sparsity": summarize([c["sa2"] for c in cases]),
        "repo_sa_standard": summarize([c["sa"] for c in cases]),
        "pyamg_default": summarize([c["pyamg_default"] for c in cases]),
        "pyamg_best_sweep": {"config": best_key, **sweep_means[best_key]},
        "pyamg_best_sweep_two_level": {"config": best_key, **summarize(two_level_best)},
        "pyamg_best_sweep_two_level_repo_aggregates": {"config": best_key, **summarize(two_level_repo_agg)},
        "pyamg_best_parallel_smoother": {"config": best_parallel_key, **sweep_means[best_parallel_key]},
        "learned_fewer_iters_than_pyamg_default_on": int(sum(c["learned"]["iters"] < c["pyamg_default"]["iters"] for c in cases)),
        "learned_ties_pyamg_default_on": int(sum(c["learned"]["iters"] == c["pyamg_default"]["iters"] for c in cases)),
        "learned_fewer_iters_than_pyamg_best_on": int(sum(c["learned"]["iters"] < c["pyamg_sweep"][best_key]["iters"] for c in cases)),
        "learned_ties_pyamg_best_on": int(sum(c["learned"]["iters"] == c["pyamg_sweep"][best_key]["iters"] for c in cases)),
        "learned_fewer_iters_than_pyamg_best_parallel_on": int(sum(c["learned"]["iters"] < c["pyamg_sweep"][best_parallel_key]["iters"] for c in cases)),
        "reference_means_from_benchmark_results": {
            "ai": ref["unseen_25_summary"]["mean_ai_iters"],
            "sa": ref["unseen_25_summary"]["mean_sa_iters"],
            "sa2": ref["unseen_25_summary"]["mean_sa2_iters"],
        },
    }
    for k, v in summary.items():
        print(k, v)

    # ---------------- 224^2 mesh-scaling problem ----------------
    prob = scaling_problem(224)
    A, b = prob.A.tocsr(), prob.b
    big = {"n_dof": int(A.shape[0]), "nnz": int(A.nnz)}
    big.update(run_repo(prob, model, repeats=3))
    ml, t_setup = timed(lambda: pyamg_default(A), 3)
    M = ml.aspreconditioner(cycle="V")
    res, t_solve = timed(lambda: pcg_solve(A, b, precond=M.matvec, rtol=RTOL, maxiter=MAXITER), 3)
    big["pyamg_default"] = {"iters": res.iterations, "converged": bool(res.converged), "setup_ms": 1e3 * t_setup,
                            "solve_ms": 1e3 * t_solve, "operator_complexity": float(ml.operator_complexity()),
                            "levels": len(ml.levels), "coarsest_n": int(ml.levels[-1].A.shape[0])}
    big["pyamg_sweep"] = {}
    for cfg in sweep:
        key = f"{cfg['strength']}|{cfg['smoother']}|{cfg['psmooth']}"
        big["pyamg_sweep"][key] = run_pyamg(A, b, cfg, repeats=1)
    parallel_224 = min((k for k in big["pyamg_sweep"] if k.split("|")[1] in ("jacobi", "chebyshev")),
                       key=lambda k: (big["pyamg_sweep"][k]["iters"], big["pyamg_sweep"][k]["solve_ms"]))
    big["pyamg_fewest_iters_parallel_smoother_key_at_224"] = parallel_224
    for key in {best_key, best_parallel_key, parallel_224, min(big["pyamg_sweep"], key=lambda k: big["pyamg_sweep"][k]["iters"])}:
        big["pyamg_sweep"][key] = run_pyamg(A, b, dict(zip(("strength", "smoother", "psmooth"), key.split("|"))), repeats=3)
    big["pyamg_best_sweep_key"] = best_key
    big["pyamg_fewest_iters_key_at_224"] = min(big["pyamg_sweep"], key=lambda k: (big["pyamg_sweep"][k]["iters"], big["pyamg_sweep"][k]["solve_ms"]))
    big["pyamg_best_sweep_two_level"] = run_pyamg(A, b, {**best_cfg, "max_levels": 2}, repeats=3)
    _, _, P0 = build_classical_aggregates(prob.grid_ij, coarsen_factor=COARSEN)
    big["pyamg_best_sweep_two_level_repo_aggregates"] = run_pyamg(
        A, b, {**best_cfg, "max_levels": 2, "aggregate": ("predefined", {"AggOp": P0.tocsr()})}, repeats=3)
    for k in ("sa", "sa2", "learned", "pyamg_default", "pyamg_best_sweep_two_level", "pyamg_best_sweep_two_level_repo_aggregates"):
        print("224^2", k, big[k])
    print("224^2 best sweep", best_key, big["pyamg_sweep"][best_key])
    print("224^2 best parallel (suite)", best_parallel_key, big["pyamg_sweep"][best_parallel_key])
    print("224^2 best parallel (224)", parallel_224, big["pyamg_sweep"][parallel_224])
    print("224^2 fewest iters", big["pyamg_fewest_iters_key_at_224"], big["pyamg_sweep"][big["pyamg_fewest_iters_key_at_224"]])

    payload = {
        "description": __doc__.strip().splitlines()[0],
        "stopping_test": f"pcg_solve, x0=0, ||r||_2/||b||_2 <= {RTOL}, maxiter {MAXITER}",
        "timing_note": "setup/solve are single-threaded wall-clock ms on CPU (SciPy or PyAMG C++ kernels) except learned setup, "
                       "whose network inference runs on " + dev + "; nx=48 cases single run, 224^2 best of three",
        "environment": {"pyamg": pyamg.__version__, "scipy": scipy.__version__, "numpy": np.__version__,
                        "torch": torch.__version__, "python": platform.python_version(),
                        "cpu": platform.processor() or platform.machine(),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "sweep_space": {"strength": {k: list(v) for k, v in STRENGTH.items()},
                        "smoother": {k: list(v) for k, v in SMOOTHER.items()},
                        "prolongator_smoothing": {k: list(v) for k, v in PSMOOTH.items()}},
        "unseen_25_summary": summary,
        "unseen_25_sweep_means": sweep_means,
        "unseen_25_cases": cases,
        "grid_224": big,
    }
    (ROOT / "results/pyamg_baseline.json").write_text(json.dumps(payload, indent=2))
    print("wrote results/pyamg_baseline.json")


if __name__ == "__main__":
    main()
