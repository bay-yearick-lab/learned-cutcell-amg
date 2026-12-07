"""Smoother swap: one fixed multigrid hierarchy, one fixed CG, only the smoother changes (NVIDIA/warp#2513).

For every problem a PyAMG smoothed-aggregation hierarchy (defaults, max_coarse=400, seeded) is
built once on the host and shared by every smoother variant. The V-cycle code, the CG settings
(warp.optim.linear.cg, one CUDA graph, check_every=0, atol=0), the right-hand side and the
stopping test (||r|| / ||b|| <= 1e-10, x0 = 0) are identical; only the per-level smoother object
differs. Smoothing cost is matched by SpMVs with A_l: with k steps, every variant does k - 1 SpMVs
in pre-smoothing from a zero guess and k in post-smoothing. FSAI also applies G and G^T per step.

Needs a Warp build with warp.optim.linear.Chebyshev, and PyAMG:
    PYTHONPATH=/path/to/warp:src .venv/bin/python scripts/warp_smoother_swap.py --steps 2 \
        --variants '^(jacobi_w2/3|jacobi_w4/3lam|fsai|cheby_default_lf0.1|repo_cheby)' --out results/warp_smoother_swap.json
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyamg
import scipy.sparse as sps
import scipy.sparse.linalg as spla

import warp as wp
from warp.optim.linear import FSAI, Chebyshev, LinearOperator, aslinearoperator, cg, preconditioner
from warp.sparse import bsr_from_triplets

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem


def lap1d(n):
    return sps.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), dtype=np.float64)


def poisson2d(n, eps=1.0):
    eye = sps.identity(n, dtype=np.float64)
    return (eps * sps.kron(eye, lap1d(n)) + sps.kron(lap1d(n), eye)).tocsr()


def poisson3d(n):
    eye = sps.identity(n, dtype=np.float64)
    T = lap1d(n)
    return (sps.kron(sps.kron(T, eye), eye) + sps.kron(sps.kron(eye, T), eye) + sps.kron(sps.kron(eye, eye), T)).tocsr()


def biharmonic2d(n):
    L = poisson2d(n)
    return (L.T @ L).tocsr()


def to_bsr(A, dtype, device):
    A = A.tocoo()
    return bsr_from_triplets(
        A.shape[0], A.shape[1],
        wp.array(A.row.astype(np.int32), dtype=int, device=device),
        wp.array(A.col.astype(np.int32), dtype=int, device=device),
        wp.array(A.data, dtype=dtype, device=device),
    )


# ----------------------------------------------------------------------------- smoothers


class ChebySmoother:
    """The proposed built-in: pre = M b, post = x += M (b - A x)."""

    def __init__(self, A, A_host, degree, lower_fraction, max_eigenvalue=None):
        self.A = A
        self.S = Chebyshev(A, degree=degree, lower_fraction=lower_fraction, max_eigenvalue=max_eigenvalue)
        self.r = wp.empty(A.shape[0], dtype=A.scalar_type, device=A.device)
        self.bound = self.S.max_eigenvalue

    def pre(self, b, x):
        self.S.matvec(b, x, x, 1.0, 0.0)

    def post(self, b, x):
        wp.copy(self.r, b)
        wp.sparse.bsr_mv(self.A, x, self.r, alpha=-1.0, beta=1.0)
        self.S.matvec(self.r, x, x, 1.0, 1.0)


class RichardsonSmoother:
    """x += w_j M (b - A x) for the weights w_j (reversed in post-smoothing), M any LinearOperator.

    With M = D^-1 and equal weights this is damped Jacobi; with M = D^-1 and weights 1/root_j of
    a Chebyshev polynomial it is the hand-written Chebyshev-Jacobi smoother of learned-cutcell-amg.
    """

    def __init__(self, A, M, weights):
        self.A, self.M, self.w = A, M, [float(w) for w in weights]
        self.r = wp.empty(A.shape[0], dtype=A.scalar_type, device=A.device)

    def _step(self, b, x, w):
        wp.copy(self.r, b)
        wp.sparse.bsr_mv(self.A, x, self.r, alpha=-1.0, beta=1.0)
        self.M.matvec(self.r, x, x, w, 1.0)

    def pre(self, b, x):
        self.M.matvec(b, x, x, self.w[0], 0.0)
        for w in self.w[1:]:
            self._step(b, x, w)

    def post(self, b, x):
        for w in reversed(self.w):
            self._step(b, x, w)


def cheby_root_weights(lmax, lmin, k):
    j = np.arange(1, k + 1)
    return 1.0 / (0.5 * (lmax + lmin) + 0.5 * (lmax - lmin) * np.cos((2 * j - 1) * np.pi / (2 * k)))


def power_estimate(A_host, inv_d, steps=20):
    """learned-cutcell-amg's estimate_spectral_radius (deterministic power iteration, seed 42)."""
    rng = np.random.default_rng(42)
    v = rng.standard_normal(A_host.shape[0])
    v /= np.linalg.norm(v)
    lam = 1.0
    for _ in range(steps):
        w = inv_d * (A_host @ v)
        lam = float(v @ w)
        v = w / np.linalg.norm(w)
    return abs(lam)


def lambda_max_true(A_host):
    d = A_host.diagonal()
    Dh = sps.diags(1.0 / np.sqrt(d))
    B = (Dh @ A_host @ Dh).tocsr()
    if B.shape[0] <= 2000:
        return float(np.linalg.eigvalsh(B.toarray())[-1])
    return float(spla.eigsh(B, k=1, which="LA", tol=1e-4, ncv=64, return_eigenvectors=False)[0])


def gpu_power_estimate(A, M, steps=40):
    """Largest eigenvalue of M A by power iteration on the device (for FSAI smoothing weights)."""
    n = A.shape[0]
    rng = np.random.default_rng(7)
    v = wp.array(rng.standard_normal(n), dtype=A.scalar_type, device=A.device)
    t = wp.empty_like(v)
    w = wp.empty_like(v)
    lam = 1.0
    for _ in range(steps):
        wp.sparse.bsr_mv(A, v, t, alpha=1.0, beta=0.0)
        M.matvec(t, w, w, 1.0, 0.0)
        vn, wn = v.numpy(), w.numpy()
        lam = float(vn @ wn / (vn @ vn))
        v = wp.array(wn / np.linalg.norm(wn), dtype=A.scalar_type, device=A.device)
    return lam


# ----------------------------------------------------------------------------- V-cycle


@wp.kernel
def _axpby(u: wp.array[Any], y: wp.array[Any], z: wp.array[Any], alpha: Any, beta: Any):
    i = wp.tid()
    result = alpha * u[i]
    if beta != type(beta)(0):
        result += beta * y[i]
    z[i] = result


class Hierarchy:
    """Device copies of a fixed hierarchy, shared by all smoother variants of one problem."""

    def __init__(self, As_host, Ps_host, dtype, device):
        self.As_host = As_host
        self.A = [to_bsr(A, dtype, device) for A in As_host[:-1]]
        self.P = [to_bsr(P, dtype, device) for P in Ps_host]
        self.R = [to_bsr(P.T.tocsr(), dtype, device) for P in Ps_host]
        coarse = As_host[-1].toarray()
        coarse = 0.5 * (coarse + coarse.T)
        self.coarse_inv = aslinearoperator(wp.array(np.linalg.inv(coarse), dtype=dtype, device=device))
        self.x = [wp.empty(A.shape[0], dtype=dtype, device=device) for A in As_host]
        self.b = [wp.empty(A.shape[0], dtype=dtype, device=device) for A in As_host]
        self.r = [wp.empty(A.shape[0], dtype=dtype, device=device) for A in As_host[:-1]]
        self.n_levels = len(As_host)
        self.dtype, self.device = dtype, device


class VCycle(LinearOperator):
    """Symmetric V-cycle, one pre- and one post-smoothing application per level."""

    def __init__(self, H, smoothers):
        self.H, self.S = H, smoothers
        n = H.As_host[0].shape[0]
        super().__init__((n, n), H.dtype, H.device, self._apply)

    def _cycle(self, l, b, x):
        H = self.H
        if l == H.n_levels - 1:
            H.coarse_inv.matvec(b, x, x, 1.0, 0.0)
            return
        A, S, r = H.A[l], self.S[l], H.r[l]
        bc, xc = H.b[l + 1], H.x[l + 1]
        S.pre(b, x)
        wp.copy(r, b)
        wp.sparse.bsr_mv(A, x, r, alpha=-1.0, beta=1.0)
        wp.sparse.bsr_mv(H.R[l], r, bc, alpha=1.0, beta=0.0)
        self._cycle(l + 1, bc, xc)
        wp.sparse.bsr_mv(H.P[l], xc, x, alpha=1.0, beta=1.0)
        S.post(b, x)

    def _apply(self, x, y, z, alpha, beta):
        H = self.H
        wp.copy(H.b[0], x)
        self._cycle(0, H.b[0], H.x[0])
        wp.launch(_axpby, z.shape[0], [H.x[0], y, z, z.dtype(alpha), z.dtype(beta)], device=z.device)


# ----------------------------------------------------------------------------- problems


def pyamg_hierarchy(A_host):
    np.random.seed(0)
    ml = pyamg.smoothed_aggregation_solver(A_host.copy().tocsr(), max_coarse=400, keep=False)
    return [lvl.A.tocsr() for lvl in ml.levels], [lvl.P.tocsr() for lvl in ml.levels[:-1]]


def two_level_hierarchy(A_host, P):
    Ac = (P.T @ A_host @ P).tocsr()
    return [A_host, 0.5 * (Ac + Ac.T)], [P]


def cutcell(nx):
    """The mesh-scaling problem of scripts/setup_and_ablation.py."""
    prob = assemble_cutcell_problem(
        nx=nx, geometry=CutGeometry("ellipse", (0.48, 0.52, 0.21, 0.13, 0.6)), anisotropy=50.0, angle=0.75,
        contrast=4.0, hetero_seed=202, force_sliver_alpha=1e-5,
    )
    return prob.A.tocsr(), prob.b


def problems():
    def rand_b(A):
        return np.random.default_rng(42).uniform(-1.0, 1.0, A.shape[0])

    def cutml(nx):
        def build():
            A, b = cutcell(nx)
            return A, b, pyamg_hierarchy(A), {}

        return build

    def model(fn):
        def build():
            A = fn()
            return A, rand_b(A), pyamg_hierarchy(A), {}

        return build

    return [
        ("cutcell1024_pyamg", cutml(1024)),
        ("poisson2d_1024_pyamg", model(lambda: poisson2d(1024))),
        ("poisson3d_128_pyamg", model(lambda: poisson3d(128))),
        ("aniso2d_1024_eps1e-2_pyamg", model(lambda: poisson2d(1024, 1.0e-2))),
        ("biharmonic2d_256_pyamg", model(lambda: biharmonic2d(256))),
        ("biharmonic2d_512_pyamg", model(lambda: biharmonic2d(512))),
    ]


# ----------------------------------------------------------------------------- variants


def sym_gershgorin(A_host):
    d = A_host.diagonal()
    s = 1.0 / np.sqrt(d)
    return float(np.max(np.asarray((sps.diags(s) @ abs(A_host) @ sps.diags(s)).sum(axis=1)).ravel()))


def sweep_variants(H, extra, steps):
    """Chebyshev interval sweep: upper bound x lower_fraction x degree, everything else fixed."""
    lam_true = [lambda_max_true(A) for A in H.As_host[:-1]]
    row = [float(np.max(np.asarray(abs(A).sum(axis=1)).ravel() / A.diagonal())) for A in H.As_host[:-1]]
    sym = [sym_gershgorin(A) for A in H.As_host[:-1]]
    uppers = {"rowG": row, "minG": [min(a, b) for a, b in zip(row, sym)], "tight": [1.05 * x for x in lam_true]}
    out = {}
    for k in steps:
        for uname, ub in uppers.items():
            for lf in (1.0 / 30.0, 0.1, 0.2, 0.3):
                out[f"cheby_{uname}_lf{lf:.3f}_k{k}"] = (
                    lambda ub=ub, lf=lf, k=k: [ChebySmoother(H.A[l], H.As_host[l], k, lf, max_eigenvalue=ub[l])
                                               for l in range(H.n_levels - 1)]
                )
    return out, lam_true, [0.0] * len(lam_true), [0.0] * len(lam_true)


def variants(H, extra, steps):
    """Smoother factories: name -> (description, callable building the per-level smoother list)."""
    lam_true = [lambda_max_true(A) for A in H.As_host[:-1]]
    repo_rho = [power_estimate(A, 1.0 / A.diagonal()) for A in H.As_host[:-1]]
    fsai_cache = {}

    def fsai_lam(l):
        # 1.1 x a 40-step power estimate of lambda_max(G^T G A), computed once per level, untimed
        if l not in fsai_cache:
            fsai_cache[l] = 1.1 * gpu_power_estimate(H.A[l], FSAI(H.A[l]))
        return fsai_cache[l]

    out = {}

    def per_level(make):
        return lambda: [make(l, H.A[l], H.As_host[l]) for l in range(H.n_levels - 1)]

    def diag(l, A, Ah):
        return preconditioner(A, "diag")  # Warp's own Jacobi operator, built on the device

    for k in steps:
        out[f"jacobi_w2/3_k{k}"] = per_level(lambda l, A, Ah, k=k: RichardsonSmoother(A, diag(l, A, Ah), [2.0 / 3.0] * k))
        out[f"jacobi_w4/3lam_k{k}"] = per_level(
            lambda l, A, Ah, k=k: RichardsonSmoother(A, diag(l, A, Ah), [4.0 / (3.0 * lam_true[l])] * k)
        )
        out[f"jacobi_w1/lam_k{k}"] = per_level(
            lambda l, A, Ah, k=k: RichardsonSmoother(A, diag(l, A, Ah), [1.0 / lam_true[l]] * k)
        )
        out[f"cheby_gershgorin_k{k}"] = per_level(lambda l, A, Ah, k=k: ChebySmoother(A, Ah, k, 1.0 / 30.0))
        # The documented smoother setting: default (guaranteed) bound, lower_fraction 0.1
        out[f"cheby_default_lf0.1_k{k}"] = per_level(lambda l, A, Ah, k=k: ChebySmoother(A, Ah, k, 0.1))
        out[f"cheby_tight_k{k}"] = per_level(
            lambda l, A, Ah, k=k: ChebySmoother(A, Ah, k, 1.0 / 30.0, max_eigenvalue=1.05 * lam_true[l])
        )

        def fsai(l, A, Ah, k=k):
            # The eigenvalue estimate is cached outside the timed setup; only FSAI(A) is timed.
            return RichardsonSmoother(A, FSAI(A), [1.0 / fsai_lam(l)] * k)

        out[f"fsai_k{k}"] = per_level(fsai)

    # learned-cutcell-amg's own hand-written Chebyshev-Jacobi weights: [0.1, 1.05] x 20-step power estimate
    def repo_cheby(l, A, Ah):
        rho = repo_rho[l]  # cached, untimed (the repo computes it on the CPU at setup)
        return RichardsonSmoother(A, diag(l, A, Ah), cheby_root_weights(1.05 * rho, 0.105 * rho, 2))

    out["repo_cheby_jacobi_k2"] = per_level(repo_cheby)

    if "learned" in extra:
        M_spai, poly = extra["learned"]
        Ml = to_bsr(M_spai, H.dtype, H.device)
        out["learned_spai_k2"] = lambda: [RichardsonSmoother(H.A[0], aslinearoperator(Ml), poly)]
    for l in range(H.n_levels - 1):
        fsai_lam(l)
    return out, lam_true, repo_rho, [fsai_cache[l] for l in range(H.n_levels - 1)]


# ----------------------------------------------------------------------------- driver


def timed(fn, device, repeat):
    times, out = [], None
    for _ in range(repeat):
        wp.synchronize_device(device)
        t0 = time.perf_counter()
        out = fn()
        wp.synchronize_device(device)
        times.append(time.perf_counter() - t0)
    return out, statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--steps", nargs="*", type=int, default=[2, 4])
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--maxiter", type=int, default=20000)
    parser.add_argument("--out", default=None)
    parser.add_argument("--sweep", action="store_true", help="Chebyshev interval sweep instead of the smoother swap")
    parser.add_argument("--variants", default=None, help="regex: run only the matching smoother variants")
    args = parser.parse_args()
    wp.config.quiet = True
    wp.init()
    dtype, device, tol = wp.float64, wp.get_device("cuda:0"), 1.0e-10
    rows = []
    for name, build in problems():
        if args.only and name not in args.only:
            continue
        A_host, b_host, (As, Ps), extra = build()
        H = Hierarchy(As, Ps, dtype, device)
        A = H.A[0]
        b = wp.array(b_host, dtype=dtype, device=device)
        x = wp.zeros(A.shape[0], dtype=dtype, device=device)
        vs, lam_true, repo_rho, fsai_lams = (sweep_variants if args.sweep else variants)(H, extra, args.steps)
        gersh = [float(np.max(np.asarray(abs(Ah).sum(axis=1)).ravel() / Ah.diagonal())) for Ah in As[:-1]]
        print(f"== {name}: n={A_host.shape[0]} levels={H.n_levels} sizes={[a.shape[0] for a in As]} "
              f"lam_true={np.round(lam_true, 3).tolist()} gershgorin={np.round(gersh, 3).tolist()} "
              f"repo_1.05xpower={np.round(1.05 * np.array(repo_rho), 3).tolist()}", flush=True)
        if args.variants:
            import re

            vs = {n: m for n, m in vs.items() if re.search(args.variants, n)}
        for vname, make in vs.items():
            make()  # JIT warm-up
            smoothers, t_setup = timed(make, device, 3)
            M = VCycle(H, smoothers)
            # atol=0: Warp's cg otherwise sets atol = tol, an absolute floor that binds when ||b|| is small
            solver = cg(A, b, x, tol=tol, atol=0.0, maxiter=args.maxiter, M=M, check_every=0, use_graph=True, run=False)

            def solve(solver=solver):
                x.zero_()
                return solver()

            solve()
            (niter, _e, _a), t_solve = timed(solve, device, args.repeat)
            iters = int(niter.numpy()[0])
            xh = x.numpy()
            relres = float(np.linalg.norm(b_host - A_host @ xh) / np.linalg.norm(b_host))
            row = {
                "problem": name, "n": int(A_host.shape[0]), "levels": H.n_levels, "smoother": vname,
                "iters": iters, "converged": bool(iters < args.maxiter and relres < 1e-6),
                "smoother_setup_ms": 1e3 * t_setup, "solve_ms": 1e3 * t_solve, "true_rel_res": relres,
                "lam_true": lam_true, "gershgorin": gersh, "repo_rho": repo_rho, "fsai_lam": fsai_lams,
            }
            if isinstance(smoothers[0], ChebySmoother):
                row["cheby_bounds"] = [s.bound for s in smoothers]
            rows.append(row)
            print(f"  {vname:22s} iters={iters:6d} solve={row['solve_ms']:9.1f} ms "
                  f"smoother setup={row['smoother_setup_ms']:8.2f} ms relres={relres:.2e}", flush=True)
            del solver, M, smoothers
        if args.out:
            Path(args.out).write_text(json.dumps({"device": device.name, "rtol": tol, "rows": rows}, indent=1))
        del H


if __name__ == "__main__":
    main()
