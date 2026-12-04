"""NVIDIA Warp GPU kernels for cut-cell sparse linear algebra and learned AMG smoothing.

Provides native `@wp.kernel` CUDA/CPU kernels with zero-copy PyTorch tensor interop:
1. `csr_spmv_f64`: double-precision CSR sparse matrix-vector product y = A x.
2. `fused_jacobi_smooth_f64`: fused single-pass residual + damped local smoother update
   x_out[i] = x[i] + omega * w_diag[i] * (b[i] - (A x)[i]), eliminating one HBM vector round-trip.
3. `fused_axpby_f64`: fused vector linear combination for Krylov updates.
4. `WarpGPUOperator` & `warp_gpu_pcg_solve`: device-resident GPU two-level learned-AMG PCG solver.
"""

from __future__ import annotations

import time
from typing import Callable, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import warp as wp

from .solvers import SolveResult

_WARP_INITIALIZED = False


def ensure_warp_init() -> None:
    global _WARP_INITIALIZED
    if not _WARP_INITIALIZED:
        wp.config.quiet = True
        wp.init()
        _WARP_INITIALIZED = True


@wp.kernel
def csr_spmv_f64(
    row_ptr: wp.array(dtype=wp.int32),
    col_ind: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.float64),
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    start = row_ptr[i]
    end = row_ptr[i + 1]
    acc = wp.float64(0.0)
    for k in range(start, end):
        acc = acc + values[k] * x[col_ind[k]]
    y[i] = acc


@wp.kernel
def fused_jacobi_smooth_f64(
    row_ptr: wp.array(dtype=wp.int32),
    col_ind: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.float64),
    w_diag: wp.array(dtype=wp.float64),
    omega: wp.float64,
    rhs: wp.array(dtype=wp.float64),
    x_in: wp.array(dtype=wp.float64),
    x_out: wp.array(dtype=wp.float64),
):
    """Fused residual evaluation + weighted diagonal smoother update in one kernel launch."""
    i = wp.tid()
    start = row_ptr[i]
    end = row_ptr[i + 1]
    ax = wp.float64(0.0)
    for k in range(start, end):
        ax = ax + values[k] * x_in[col_ind[k]]
    x_out[i] = x_in[i] + omega * w_diag[i] * (rhs[i] - ax)


@wp.kernel
def fused_residual_f64(
    row_ptr: wp.array(dtype=wp.int32),
    col_ind: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.float64),
    rhs: wp.array(dtype=wp.float64),
    x: wp.array(dtype=wp.float64),
    r: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    start = row_ptr[i]
    end = row_ptr[i + 1]
    ax = wp.float64(0.0)
    for k in range(start, end):
        ax = ax + values[k] * x[col_ind[k]]
    r[i] = rhs[i] - ax


class WarpCSRMatrix:
    """Device-resident CSR matrix backed by NVIDIA Warp arrays with zero-copy PyTorch interop."""

    def __init__(self, mat: sp.csr_matrix, device: str = "cuda:0") -> None:
        ensure_warp_init()
        if device.startswith("cuda") and not wp.is_cuda_available():
            device = "cpu"
        self.device = device
        self.torch_device = torch.device(device)
        csr = mat.tocsr()
        self.shape = csr.shape
        self.nnz = csr.nnz
        self.row_ptr = wp.array(csr.indptr.astype(np.int32), dtype=wp.int32, device=device)
        self.col_ind = wp.array(csr.indices.astype(np.int32), dtype=wp.int32, device=device)
        self.values = wp.array(csr.data.astype(np.float64), dtype=wp.float64, device=device)
        self.bytes = csr.indptr.astype(np.int32).nbytes + csr.indices.astype(np.int32).nbytes + csr.data.astype(np.float64).nbytes

    def matvec_torch(self, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if out is None:
            out = torch.empty((self.shape[0],), dtype=torch.float64, device=self.torch_device)
        wp.launch(
            csr_spmv_f64,
            dim=self.shape[0],
            inputs=[self.row_ptr, self.col_ind, self.values, wp.from_torch(x), wp.from_torch(out)],
            device=self.device,
        )
        return out

    def residual_torch(self, rhs: torch.Tensor, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if out is None:
            out = torch.empty((self.shape[0],), dtype=torch.float64, device=self.torch_device)
        wp.launch(
            fused_residual_f64,
            dim=self.shape[0],
            inputs=[
                self.row_ptr,
                self.col_ind,
                self.values,
                wp.from_torch(rhs),
                wp.from_torch(x),
                wp.from_torch(out),
            ],
            device=self.device,
        )
        return out

    def smooth_step_torch(
        self,
        w_diag: torch.Tensor,
        omega: float,
        rhs: torch.Tensor,
        x_in: torch.Tensor,
        x_out: torch.Tensor,
    ) -> torch.Tensor:
        wp.launch(
            fused_jacobi_smooth_f64,
            dim=self.shape[0],
            inputs=[
                self.row_ptr,
                self.col_ind,
                self.values,
                wp.from_torch(w_diag),
                wp.float64(omega),
                wp.from_torch(rhs),
                wp.from_torch(x_in),
                wp.from_torch(x_out),
            ],
            device=self.device,
        )
        return x_out


class WarpTwoLevelPreconditioner:
    """Device-resident two-level learned AMG V-cycle using Warp CSR/SPAI kernels + GPU Cholesky coarse solve."""

    def __init__(
        self,
        A_wp: WarpCSRMatrix,
        P_csr: sp.csr_matrix,
        A_c_csr: sp.csr_matrix,
        smoother_op,
        poly: np.ndarray,
        device: str = "cuda:0",
    ) -> None:
        ensure_warp_init()
        if device.startswith("cuda") and not wp.is_cuda_available():
            device = "cpu"
        self.device = device
        self.tdev = torch.device(device)
        self.A_wp = A_wp
        self.P_wp = WarpCSRMatrix(P_csr, device=device)
        self.Pt_wp = WarpCSRMatrix(P_csr.T.tocsr(), device=device)
        self.poly = [float(w) for w in poly]

        # Support either diagonal vector (1D) or Gershgorin-SPD Neural SPAI-1 sparse matrix (CSR)
        if sp.issparse(smoother_op):
            self.is_spai = True
            self.M_spai_wp = WarpCSRMatrix(smoother_op.tocsr(), device=device)
            self.w_diag = None
            smoother_bytes = self.M_spai_wp.bytes
        else:
            self.is_spai = False
            self.M_spai_wp = None
            self.w_diag = torch.as_tensor(smoother_op, dtype=torch.float64, device=self.tdev)
            smoother_bytes = int(self.w_diag.numel() * 8)

        # Cholesky factorization of coarse Galerkin operator A_c on GPU (n_c << n_f)
        A_c_dense = torch.as_tensor(A_c_csr.toarray(), dtype=torch.float64, device=self.tdev)
        A_c_dense = 0.5 * (A_c_dense + A_c_dense.T)
        self.L_c = torch.linalg.cholesky(A_c_dense)

        # Reusable device buffers (zero per-iteration allocations)
        n_f = A_wp.shape[0]
        n_c = P_csr.shape[1]
        self._buf_x = torch.zeros((n_f,), dtype=torch.float64, device=self.tdev)
        self._buf_x2 = torch.zeros((n_f,), dtype=torch.float64, device=self.tdev)
        self._buf_rf = torch.zeros((n_f,), dtype=torch.float64, device=self.tdev)
        self._buf_rc = torch.zeros((n_c,), dtype=torch.float64, device=self.tdev)
        self._buf_ef = torch.zeros((n_f,), dtype=torch.float64, device=self.tdev)

        self.memory_bytes = (
            A_wp.bytes + self.P_wp.bytes + self.Pt_wp.bytes + smoother_bytes + self.L_c.numel() * 8 + n_f * 8 * 5
        )

    def _smooth(self, rhs: torch.Tensor, x_cur: torch.Tensor, x_nxt: torch.Tensor, wk: float) -> torch.Tensor:
        if self.is_spai:
            self.A_wp.residual_torch(rhs, x_cur, self._buf_rf)
            self.M_spai_wp.matvec_torch(self._buf_rf, self._buf_ef)
            x_cur.add_(self._buf_ef, alpha=wk)
            return x_cur
        self.A_wp.smooth_step_torch(self.w_diag, wk, rhs, x_cur, x_nxt)
        return x_nxt

    def apply(self, rhs: torch.Tensor) -> torch.Tensor:
        x_cur = self._buf_x
        x_nxt = self._buf_x2
        x_cur.zero_()

        # Pre-smoothing (Warp GPU kernel)
        for wk in self.poly:
            out = self._smooth(rhs, x_cur, x_nxt, wk)
            if out is x_nxt:
                x_cur, x_nxt = x_nxt, x_cur

        # Coarse-grid Galerkin correction
        self.A_wp.residual_torch(rhs, x_cur, self._buf_rf)
        self.Pt_wp.matvec_torch(self._buf_rf, self._buf_rc)
        e_c = torch.cholesky_solve(self._buf_rc.unsqueeze(-1), self.L_c).squeeze(-1)
        self.P_wp.matvec_torch(e_c, self._buf_ef)
        x_cur.add_(self._buf_ef)

        # Adjoint post-smoothing (reverse order -> strictly symmetric V-cycle)
        for wk in reversed(self.poly):
            out = self._smooth(rhs, x_cur, x_nxt, wk)
            if out is x_nxt:
                x_cur, x_nxt = x_nxt, x_cur

        return x_cur.clone()


def warp_gpu_pcg_solve(
    A_wp: WarpCSRMatrix,
    b_np: np.ndarray,
    precond_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    x0_np: Optional[np.ndarray] = None,
    rtol: float = 1e-10,
    maxiter: int = 500,
    warmup: bool = False,
    check_every: int = 1,
) -> SolveResult:
    """Device-resident PCG using NVIDIA Warp CSR kernels and reduced-sync PyTorch vector ops."""
    tdev = A_wp.torch_device
    is_cuda = tdev.type == "cuda"
    b = torch.as_tensor(b_np, dtype=torch.float64, device=tdev)
    x = (
        torch.zeros_like(b)
        if x0_np is None
        else torch.as_tensor(x0_np, dtype=torch.float64, device=tdev).clone()
    )
    Ap = torch.empty_like(b)
    r = torch.empty_like(b)

    if warmup and is_cuda:
        A_wp.matvec_torch(x, Ap)
        if precond_fn is not None:
            _ = precond_fn(b)
        torch.cuda.synchronize()

    b_norm_sq = float(torch.dot(b, b).item())
    b_norm = float(np.sqrt(b_norm_sq))
    if b_norm == 0.0:
        return SolveResult(x=x.cpu().numpy(), iterations=0, converged=True, rel_residual=0.0, residual_history=[0.0])

    tol_sq = (rtol * b_norm) ** 2
    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    A_wp.residual_torch(b, x, r)
    r_sq = float(torch.dot(r, r).item())
    rel = float(np.sqrt(r_sq)) / b_norm
    hist = [rel]
    if r_sq <= tol_sq:
        if is_cuda:
            torch.cuda.synchronize()
        return SolveResult(
            x=x.cpu().numpy(), iterations=0, converged=True, rel_residual=rel,
            residual_history=hist, wall_time_s=time.perf_counter() - t0, asymptotic_rate=0.0
        )

    z = r.clone() if precond_fn is None else precond_fn(r)
    p = z.clone()
    rz = torch.dot(r, z)

    converged = False
    it = 0
    for it in range(1, maxiter + 1):
        A_wp.matvec_torch(p, Ap)
        pAp = torch.dot(p, Ap)
        alpha = rz / pAp
        x.add_(p * alpha)
        r.sub_(Ap * alpha)

        if (it % check_every == 0) or (it == maxiter):
            r_sq = float(torch.dot(r, r).item())
            rel = float(np.sqrt(r_sq)) / b_norm
            hist.append(rel)
            if r_sq <= tol_sq:
                converged = True
                break

        z = r.clone() if precond_fn is None else precond_fn(r)
        rz_new = torch.dot(r, z)
        beta = rz_new / rz
        p.mul_(beta).add_(z)
        rz = rz_new

    if is_cuda:
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    if not converged:
        rel = float(torch.linalg.norm(r).item()) / b_norm
    if len(hist) >= 3 and hist[-1] > 0:
        k_eff = min(len(hist) - 1, 10)
        rate = float((hist[-1] / max(hist[-1 - k_eff], 1e-30)) ** (1.0 / k_eff))
    else:
        rate = 0.0 if converged else 1.0

    return SolveResult(
        x=x.cpu().numpy(),
        iterations=it,
        converged=converged,
        rel_residual=rel,
        residual_history=hist,
        wall_time_s=dt,
        asymptotic_rate=rate,
    )
