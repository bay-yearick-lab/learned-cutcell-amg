"""Multilevel learned AMG on ``warp.optim.linear``: learned fine level, Chebyshev-smoothed coarse levels.

The two-level solver in :mod:`learned_cutcell_amg.warp_kernels` factors the Galerkin coarse
operator densely, so its memory grows with the square of the coarse size: 1.1 GB at 448^2
(11,771 coarse unknowns) and about 29 GB at 1024^2 (60,604), past a 16 GB GPU. This module
replaces the dense coarse solve with a recursive smoothed-aggregation hierarchy and runs the
whole solve phase on Warp's sparse types and solvers:

* level 0 keeps the learned operators: the prolongator ``P_theta`` and the learned SPD
  smoother ``M_S`` with its learned Chebyshev weights;
* levels 1 and below have no learned smoother (the network predicts operators for the fine
  matrix only), so they use ``warp.optim.linear.Chebyshev``: an SpMV-only polynomial whose
  default Gershgorin bound keeps each smoother an A-norm contraction, so the symmetric V-cycle
  stays SPD without any eigenvalue estimate;
* the V-cycle is a ``warp.optim.linear.LinearOperator`` passed to ``warp.optim.linear.cg``,
  which captures the whole solve, V-cycles included, in one CUDA graph with a device-side
  stopping test.

Coarse levels reuse the repo's geometric aggregation: a coarse unknown is a block of fine grid
cells, so it inherits a grid position, and each coarser level aggregates 2x2 blocks of those.

``warp.optim.linear.Chebyshev`` is proposed in NVIDIA/warp#2513. Until it is released, run
with a Warp build that has it; the other smoothers work with any Warp >= 1.10.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence

import numpy as np
import scipy.sparse as sp
import warp as wp
from warp.optim.linear import FSAI, LinearOperator, aslinearoperator, cg, preconditioner
from warp.sparse import bsr_from_triplets, bsr_mv

from .solvers import build_classical_aggregates
from .learned_amg import build_base_sa_prolongator

try:
    from warp.optim.linear import Chebyshev
except ImportError:  # Warp without NVIDIA/warp#2513
    Chebyshev = None


def to_bsr(A: sp.spmatrix, device, dtype=wp.float64):
    """Copy a SciPy sparse matrix to a Warp BSR matrix with 1x1 blocks."""
    A = sp.coo_matrix(A)
    return bsr_from_triplets(
        A.shape[0],
        A.shape[1],
        wp.array(A.row.astype(np.int32), dtype=int, device=device),
        wp.array(A.col.astype(np.int32), dtype=int, device=device),
        wp.array(A.data.astype(np.float64), dtype=dtype, device=device),
    )


# --------------------------------------------------------------------------- hierarchy


@dataclass
class Hierarchy:
    """Host-side multigrid hierarchy: ``A[l]``, ``P[l]`` (``A[l+1] = P[l]^T A[l] P[l]``)."""

    A: List[sp.csr_matrix]
    P: List[sp.csr_matrix]
    setup_s: float = 0.0
    info: dict = field(default_factory=dict)

    @property
    def sizes(self) -> List[int]:
        return [a.shape[0] for a in self.A]

    def operator_complexity(self) -> float:
        return sum(a.nnz for a in self.A) / self.A[0].nnz


def _galerkin(A: sp.csr_matrix, P: sp.csr_matrix) -> sp.csr_matrix:
    Ac = (P.T @ A @ P).tocsr()
    return (0.5 * (Ac + Ac.T)).tocsr()


def build_hierarchy(
    A: sp.csr_matrix,
    P0: sp.csr_matrix,
    coarse_grid_ij: np.ndarray,
    max_coarse: int = 1000,
    coarsen_factor: int = 2,
    max_levels: int = 12,
) -> Hierarchy:
    """Recursive SA below a given fine-level prolongator ``P0`` (learned or classical).

    ``coarse_grid_ij`` holds the grid position of each column of ``P0`` (the block index of its
    aggregate). Each coarser level aggregates ``coarsen_factor`` x ``coarsen_factor`` blocks of
    those positions and smooths the tentative prolongator once (``omega = 4 / (3 rho)``).
    """
    t0 = time.perf_counter()
    As, Ps = [A.tocsr()], [P0.tocsr()]
    Ac = _galerkin(As[0], Ps[0])
    grid = np.asarray(coarse_grid_ij)
    while Ac.shape[0] > max_coarse and len(As) + 1 < max_levels:
        agg, n_c, T = build_classical_aggregates(grid, coarsen_factor=coarsen_factor)
        if n_c >= Ac.shape[0]:
            break
        P, _ = build_base_sa_prolongator(Ac, T, np.zeros(Ac.shape[0], dtype=bool), smooth_passes=1)
        As.append(Ac)
        Ps.append(P)
        coarse = np.zeros((n_c, 2), dtype=grid.dtype)
        coarse[agg] = grid // coarsen_factor
        grid = coarse
        Ac = _galerkin(Ac, P)
    As.append(Ac)
    return Hierarchy(As, Ps, setup_s=time.perf_counter() - t0)


def aggregate_positions(grid_ij: np.ndarray, coarsen_factor: int) -> np.ndarray:
    """Grid position of each aggregate built by ``build_classical_aggregates(grid_ij, coarsen_factor)``."""
    agg, n_c, _ = build_classical_aggregates(grid_ij, coarsen_factor=coarsen_factor)
    pos = np.zeros((n_c, 2), dtype=np.asarray(grid_ij).dtype)
    pos[agg] = np.asarray(grid_ij) // coarsen_factor
    return pos


# --------------------------------------------------------------------------- smoothers


class ChebyshevSmoother:
    """``warp.optim.linear.Chebyshev`` as a smoother: pre ``x = M b``, post ``x += M (b - A x)``."""

    def __init__(self, A, degree: int = 2, lower_fraction: float = 0.1, max_eigenvalue=None):
        if Chebyshev is None:
            raise ImportError("ChebyshevSmoother needs warp.optim.linear.Chebyshev (NVIDIA/warp#2513)")
        self.A = A
        self.S = Chebyshev(A, degree=degree, lower_fraction=lower_fraction, max_eigenvalue=max_eigenvalue)
        self.r = wp.empty(A.shape[0], dtype=A.scalar_type, device=A.device)

    def pre(self, b, x):
        self.S.matvec(b, x, x, 1.0, 0.0)

    def post(self, b, x):
        wp.copy(self.r, b)
        bsr_mv(self.A, x, self.r, alpha=-1.0, beta=1.0)
        self.S.matvec(self.r, x, x, 1.0, 1.0)


class RichardsonSmoother:
    """``x += w_j M (b - A x)`` over the weights (reversed in post-smoothing); ``M`` any operator.

    ``M = D^-1`` with equal weights is damped Jacobi; ``M`` = the learned SPAI with the learned
    Chebyshev weights is the repo's learned fine-level smoother.
    """

    def __init__(self, A, M, weights: Sequence[float]):
        self.A, self.M, self.w = A, M, [float(w) for w in weights]
        self.r = wp.empty(A.shape[0], dtype=A.scalar_type, device=A.device)

    def _step(self, b, x, w):
        wp.copy(self.r, b)
        bsr_mv(self.A, x, self.r, alpha=-1.0, beta=1.0)
        self.M.matvec(self.r, x, x, w, 1.0)

    def pre(self, b, x):
        self.M.matvec(b, x, x, self.w[0], 0.0)
        for w in self.w[1:]:
            self._step(b, x, w)

    def post(self, b, x):
        for w in reversed(self.w):
            self._step(b, x, w)


def chebyshev_smoother(degree: int = 2, lower_fraction: float = 0.1):
    return lambda level, A, A_host: ChebyshevSmoother(A, degree, lower_fraction)


def jacobi_smoother(sweeps: int = 2, omega: float | Callable[[int, sp.csr_matrix], float] = 2.0 / 3.0):
    def make(level, A, A_host):
        w = omega(level, A_host) if callable(omega) else omega
        return RichardsonSmoother(A, preconditioner(A, "diag"), [w] * sweeps)

    return make


def fsai_smoother(sweeps: int = 2, omega: float | Callable[[int, Any], float] = 1.0):
    def make(level, A, A_host):
        M = FSAI(A)
        w = omega(level, A, M) if callable(omega) else omega
        return RichardsonSmoother(A, M, [w] * sweeps)

    return make


# --------------------------------------------------------------------------- V-cycle


@wp.kernel
def _axpby(u: wp.array(dtype=Any), y: wp.array(dtype=Any), z: wp.array(dtype=Any), alpha: Any, beta: Any):
    i = wp.tid()
    result = alpha * u[i]
    if beta != type(beta)(0):
        result += beta * y[i]
    z[i] = result


class WarpVCycle(LinearOperator):
    """Symmetric V-cycle on Warp BSR matrices, usable as ``M`` in ``warp.optim.linear.cg``.

    Args:
        H: host hierarchy.
        fine_smoother: smoother object for level 0 (for example the learned SPAI smoother).
        coarse_smoother: factory ``(level, A_bsr, A_host) -> smoother`` for levels 1 and below.
        device: Warp device.
    """

    def __init__(self, H: Hierarchy, fine_smoother_factory, coarse_smoother_factory, device="cuda:0"):
        device = wp.get_device(device)
        dtype = wp.float64
        self.H = H
        t0 = time.perf_counter()
        self.A = [to_bsr(a, device) for a in H.A[:-1]]
        self.P = [to_bsr(p, device) for p in H.P]
        self.R = [to_bsr(p.T.tocsr(), device) for p in H.P]
        coarse = H.A[-1].toarray()
        self.coarse_inv = aslinearoperator(wp.array(np.linalg.inv(0.5 * (coarse + coarse.T)), dtype=dtype, device=device))
        self.x = [wp.empty(a.shape[0], dtype=dtype, device=device) for a in H.A]
        self.b = [wp.empty(a.shape[0], dtype=dtype, device=device) for a in H.A]
        self.r = [wp.empty(a.shape[0], dtype=dtype, device=device) for a in H.A[:-1]]
        wp.synchronize_device(device)
        self.transfer_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.S = [fine_smoother_factory(0, self.A[0], H.A[0])]
        self.S += [coarse_smoother_factory(l, self.A[l], H.A[l]) for l in range(1, len(self.A))]
        wp.synchronize_device(device)
        self.smoother_setup_s = time.perf_counter() - t0
        n = H.A[0].shape[0]
        super().__init__((n, n), dtype, device, self._apply)

    def _cycle(self, l, b, x):
        if l == len(self.A):
            self.coarse_inv.matvec(b, x, x, 1.0, 0.0)
            return
        A, S, r = self.A[l], self.S[l], self.r[l]
        bc, xc = self.b[l + 1], self.x[l + 1]
        S.pre(b, x)
        wp.copy(r, b)
        bsr_mv(A, x, r, alpha=-1.0, beta=1.0)
        bsr_mv(self.R[l], r, bc, alpha=1.0, beta=0.0)
        self._cycle(l + 1, bc, xc)
        bsr_mv(self.P[l], xc, x, alpha=1.0, beta=1.0)
        S.post(b, x)

    def _apply(self, x, y, z, alpha, beta):
        wp.copy(self.b[0], x)
        self._cycle(0, self.b[0], self.x[0])
        wp.launch(_axpby, z.shape[0], [self.x[0], y, z, z.dtype(alpha), z.dtype(beta)], device=z.device)


def learned_fine_smoother(M_spai: sp.csr_matrix, poly: Sequence[float]):
    """Factory for the repo's learned level-0 smoother: Chebyshev-weighted steps with the learned SPAI."""

    def make(level, A, A_host):
        return RichardsonSmoother(A, aslinearoperator(to_bsr(M_spai, A.device)), poly)

    return make


# --------------------------------------------------------------------------- solve


@dataclass
class WarpSolve:
    x: np.ndarray
    iterations: int
    rel_residual: float
    solve_s: float


class WarpCG:
    """Graph-captured ``warp.optim.linear.cg``: the stopping test runs on the device, no host syncs."""

    def __init__(self, A_host: sp.csr_matrix, M: LinearOperator, rtol: float = 1e-10, maxiter: int = 1000, device="cuda:0"):
        self.A_host = A_host
        self.A = to_bsr(A_host, device)
        self.b = wp.zeros(A_host.shape[0], dtype=wp.float64, device=device)
        self.x = wp.zeros(A_host.shape[0], dtype=wp.float64, device=device)
        self.device = wp.get_device(device)
        # atol=0: cg otherwise uses atol = rtol as an absolute floor, which binds for small ||b||.
        # On CUDA the whole solve is one graph with a device-side stopping test (check_every=0).
        cuda = self.device.is_cuda
        self._solver = cg(self.A, self.b, self.x, tol=rtol, atol=0.0, maxiter=maxiter, M=M,
                          check_every=0 if cuda else 1, use_graph=cuda, run=False)

    def solve(self, b: np.ndarray) -> WarpSolve:
        wp.copy(self.b, wp.array(b, dtype=wp.float64, device=self.device))
        self.x.zero_()
        wp.synchronize_device(self.device)
        t0 = time.perf_counter()
        niter, _, _ = self._solver()
        wp.synchronize_device(self.device)
        dt = time.perf_counter() - t0
        x = self.x.numpy()
        rel = float(np.linalg.norm(b - self.A_host @ x) / np.linalg.norm(b))
        return WarpSolve(x=x, iterations=int(niter.numpy()[0]), rel_residual=rel, solve_s=dt)
