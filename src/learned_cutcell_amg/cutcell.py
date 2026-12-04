"""Cut-cell elliptic PDE discretization with polynomial-preserving aggregation.

Discretizes the anisotropic, heterogeneous elliptic PDE

    -div(K(x) grad u) + sigma * u = f    in Omega = {x in [0,1]^2 : phi(x) < 0}

with Q1 bilinear finite elements integrated over the cut domain Omega via
high-order Gauss quadrature, followed by polynomial-preserving cut-cell
aggregation E (Galerkin restriction A = E^T A_raw E, M = E^T M_raw E).

Key mathematical invariants verified by the test suite:
1. Exact constant- and linear-mode preservation: E @ 1 = 1, E @ x = x.
2. Exact discrete flux conservation: 1^T (A_neumann u) = 0 to ~1e-15.
3. Sliver-independent conditioning: condition number of M = E^T M_raw E stays
   O(1) even as cut-cell volume fractions drop to 1e-5 (vs 1e8-1e11 raw).
4. Second-order O(h^2) L2 accuracy under Method of Manufactured Solutions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class CutGeometry:
    """Level-set description phi(x, y) < 0 of an embedded boundary in [0, 1]^2."""

    kind: str  # "full", "oblique", "circle", "ellipse", "wavy"
    params: Tuple[float, ...] = ()

    def phi(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.kind == "full":
            return -np.ones_like(x, dtype=np.float64)
        if self.kind == "oblique":
            # Line normal (cos(theta), sin(theta)), fluid where n . (x - p0) < 0
            theta, offset = self.params
            nx_v, ny_v = np.cos(theta), np.sin(theta)
            return nx_v * (x - 0.5) + ny_v * (y - 0.5) - offset
        if self.kind == "circle":
            cx, cy, r = self.params
            # Fluid outside circular obstacle: phi < 0 outside, > 0 inside
            return r - np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + 1e-30)
        if self.kind == "ellipse":
            cx, cy, rx, ry, angle = self.params
            ca, sa = np.cos(angle), np.sin(angle)
            dx, dy = x - cx, y - cy
            xr = ca * dx + sa * dy
            yr = -sa * dx + ca * dy
            return 1.0 - np.sqrt((xr / rx) ** 2 + (yr / ry) ** 2 + 1e-30)
        if self.kind == "wavy":
            # Fluid inside wavy channel: y < y_top(x)
            y0, amp, freq, phase = self.params
            return y - (y0 + amp * np.sin(2.0 * np.pi * freq * x + phase))
        raise ValueError(f"Unknown geometry kind: {self.kind}")


@dataclass
class CutCellProblem:
    """Assembled cut-cell elliptic PDE system (aggregated and raw)."""

    nx: int
    ny: int
    h: float
    geometry: CutGeometry
    anisotropy: float
    angle: float
    contrast: float
    # Aggregated SPD system (after Dirichlet elimination or penalty/weak BC)
    A: sp.csr_matrix
    M: sp.csr_matrix
    A_neumann: sp.csr_matrix
    b: np.ndarray
    # Raw (unaggregated) operators for conditioning comparisons
    A_raw: sp.csr_matrix
    M_raw: sp.csr_matrix
    # Aggregation prolongation E: raw active DOFs -> aggregated root DOFs
    E: sp.csr_matrix
    # Coordinates & per-DOF metadata (length = n_dof = A.shape[0])
    coords: np.ndarray          # (n_dof, 2)
    raw_coords: np.ndarray      # (n_raw, 2)
    grid_ij: np.ndarray         # (n_dof, 2) integer grid coordinates (i, j)
    dof_vol_frac: np.ndarray    # (n_dof,) average incident cell volume fraction
    dof_is_cut: np.ndarray      # (n_dof,) float 0/1 indicator of cut-boundary DOF
    dof_is_dirichlet: np.ndarray  # (n_dof,) bool indicator of strong Dirichlet DOF
    cell_alpha: np.ndarray      # (ny, nx) fluid volume fraction per cell
    min_sliver_alpha: float
    n_sliver_nodes: int
    # Exact/reference fields if MMS
    u_exact: Optional[np.ndarray] = None
    kappa_field: Optional[np.ndarray] = None  # (ny, nx) scalar heterogeneity


def _q1_shape_and_grad(xi: np.ndarray, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear Q1 shape functions on reference square [0, 1]^2.

    Node ordering: 0=(0,0), 1=(1,0), 2=(1,1), 3=(0,1).
    """
    N = np.stack(
        [
            (1.0 - xi) * (1.0 - eta),
            xi * (1.0 - eta),
            xi * eta,
            (1.0 - xi) * eta,
        ],
        axis=-1,
    )
    dN_dxi = np.stack(
        [
            -(1.0 - eta),
            (1.0 - eta),
            eta,
            -eta,
        ],
        axis=-1,
    )
    dN_deta = np.stack(
        [
            -(1.0 - xi),
            -xi,
            xi,
            (1.0 - xi),
        ],
        axis=-1,
    )
    return N, dN_dxi, dN_deta


def _diffusion_tensor(
    x: np.ndarray,
    y: np.ndarray,
    anisotropy: float,
    angle: float,
    contrast: float,
    hetero_seed: int = 0,
    kappa_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return symmetric positive-definite 2x2 tensor components (kxx, kxy, kyy) and scalar kappa."""
    if kappa_fn is not None:
        kappa = np.asarray(kappa_fn(x, y), dtype=np.float64)
    elif contrast > 1.0:
        rng = np.random.default_rng(hetero_seed)
        # Smooth multiscale log-normal / trigonometric contrast field
        kx1, ky1 = rng.uniform(1.0, 3.0, size=2)
        ph1, ph2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
        wave = np.sin(2.0 * np.pi * (kx1 * x + 0.3 * y) + ph1) * np.cos(
            2.0 * np.pi * (ky1 * y - 0.2 * x) + ph2
        )
        # Map wave in [-1, 1] smoothly to [1, contrast]
        kappa = np.exp(0.5 * np.log(contrast) * (wave + 1.0))
    else:
        kappa = np.ones_like(x, dtype=np.float64)

    # Spatially varying or constant rotation angle
    c, s = np.cos(angle), np.sin(angle)
    # R diag(1, anisotropy) R^T
    kxx = kappa * (c * c + anisotropy * s * s)
    kyy = kappa * (s * s + anisotropy * c * c)
    kxy = kappa * (1.0 - anisotropy) * c * s
    return kxx, kxy, kyy, kappa


def _clip_square_by_levelset(
    x0: float, y0: float, hx: float, hy: float, phi_corners: np.ndarray
) -> np.ndarray:
    """Clip cell [x0, x0+hx] x [y0, y0+hy] to the fluid polygon {phi_lin <= 0} via marching-squares."""
    verts = [
        (x0, y0, float(phi_corners[0])),
        (x0 + hx, y0, float(phi_corners[1])),
        (x0 + hx, y0 + hy, float(phi_corners[2])),
        (x0, y0 + hy, float(phi_corners[3])),
    ]
    poly = []
    for k in range(4):
        x1, y1, p1 = verts[k]
        x2, y2, p2 = verts[(k + 1) % 4]
        in1 = p1 <= 0.0
        in2 = p2 <= 0.0
        if in1:
            poly.append((x1, y1))
        if in1 != in2:
            denom = p1 - p2
            t = p1 / denom if abs(denom) > 1e-30 else 0.5
            t = max(0.0, min(1.0, t))
            poly.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
    if len(poly) < 3:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(poly, dtype=np.float64)


# 6-point degree-4 symmetric Gauss quadrature on the reference triangle {(u,v): u>=0, v>=0, u+v<=1}
_TRI_BARY = np.array(
    [
        [0.445948490915965, 0.445948490915965, 0.108103018168070],
        [0.445948490915965, 0.108103018168070, 0.445948490915965],
        [0.108103018168070, 0.445948490915965, 0.445948490915965],
        [0.091576213509771, 0.091576213509771, 0.816847572980459],
        [0.091576213509771, 0.816847572980459, 0.091576213509771],
        [0.816847572980459, 0.091576213509771, 0.091576213509771],
    ],
    dtype=np.float64,
)
_TRI_W = np.array(
    [
        0.223381589678011,
        0.223381589678011,
        0.223381589678011,
        0.109951743655322,
        0.109951743655322,
        0.109951743655322,
    ],
    dtype=np.float64,
)


def _polygon_quadrature(poly: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Triangulate convex fluid polygon and return exact degree-4 quadrature points (xs, ys, ws, area)."""
    if len(poly) < 3:
        empty = np.zeros((0,), dtype=np.float64)
        return empty, empty, empty, 0.0
    p0 = poly[0]
    xs_list, ys_list, ws_list = [], [], []
    total_area = 0.0
    for k in range(1, len(poly) - 1):
        p1, p2 = poly[k], poly[k + 1]
        area = 0.5 * abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
        if area <= 1e-30:
            continue
        total_area += area
        pts = _TRI_BARY[:, 0:1] * p0 + _TRI_BARY[:, 1:2] * p1 + _TRI_BARY[:, 2:3] * p2
        xs_list.append(pts[:, 0])
        ys_list.append(pts[:, 1])
        ws_list.append(_TRI_W * area)
    if not xs_list:
        empty = np.zeros((0,), dtype=np.float64)
        return empty, empty, empty, 0.0
    return np.concatenate(xs_list), np.concatenate(ys_list), np.concatenate(ws_list), total_area


def assemble_cutcell_problem(
    nx: int = 32,
    ny: Optional[int] = None,
    geometry: Optional[CutGeometry] = None,
    anisotropy: float = 10.0,
    angle: float = 0.4,
    contrast: float = 1.0,
    sigma: float = 0.0,
    alpha_thresh: float = 0.50,
    dirichlet_bc: str = "outer",
    nitsche_gamma: float = 20.0,
    quad_order: int = 4,
    hetero_seed: int = 0,
    kappa_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    rhs_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    u_exact_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    force_sliver_alpha: Optional[float] = None,
) -> CutCellProblem:
    """Assemble a 2D cut-cell elliptic system with polynomial-preserving aggregation.

    Parameters
    ----------
    nx, ny : int
        Number of background Cartesian cells along x and y.
    geometry : CutGeometry
        Embedded boundary level set phi(x, y) < 0.
    anisotropy : float
        Eigenvalue ratio gamma >= 1 of the diffusion tensor.
    angle : float
        Rotation angle (radians) of the principal anisotropy axis.
    contrast : float
        Smooth spatial coefficient contrast ratio >= 1.
    sigma : float
        Non-negative reaction/mass shift (sigma * u).
    alpha_thresh : float
        Cells with 0 < alpha < alpha_thresh are treated as sliver cells and their
        ill-posed DOFs are aggregated onto nearest well-posed root cells.
    dirichlet_bc : str
        "outer" applies homogeneous Dirichlet BC on outer domain edges x in {0,1} or y in {0,1};
        "mms" applies exact u_exact_fn Dirichlet BC on outer edges;
        "neumann" leaves natural zero-flux BC everywhere (uses sigma > 0 or pure Neumann matrix).
    force_sliver_alpha : float, optional
        If provided, scales the quadrature weights of the smallest cut cell(s) to
        explicitly test extreme sliver ratios down to e.g. 1e-5.
    """
    if ny is None:
        ny = nx
    if geometry is None:
        geometry = CutGeometry("circle", (0.52, 0.48, 0.21))

    h = 1.0 / nx
    hy = 1.0 / ny
    # 1D Gauss-Legendre rule on [0, 1]
    gp1d, gw1d = np.polynomial.legendre.leggauss(quad_order)
    gp1d = 0.5 * (gp1d + 1.0)
    gw1d = 0.5 * gw1d
    qxi, qeta = np.meshgrid(gp1d, gp1d, indexing="xy")
    qxi = qxi.ravel()
    qeta = qeta.ravel()
    qw = np.outer(gw1d, gw1d).ravel()  # (nq,)
    nq = len(qw)

    N_q, dN_dxi_q, dN_deta_q = _q1_shape_and_grad(qxi, qeta)  # (nq, 4)
    dN_dx_q = dN_dxi_q / h
    dN_dy_q = dN_deta_q / hy

    # Vectorized cell coordinates
    cx_idx, cy_idx = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")  # (ny, nx)
    x0 = (cx_idx * h)[..., None]      # (ny, nx, 1)
    y0 = (cy_idx * hy)[..., None]     # (ny, nx, 1)
    xq = x0 + qxi[None, None, :] * h  # (ny, nx, nq)
    yq = y0 + qeta[None, None, :] * hy

    phi_q = geometry.phi(xq, yq)
    inside_q = (phi_q < 0.0).astype(np.float64)

    # For very thin slivers that might miss coarse quadrature points, check cell corners
    # and use a refined sub-quadrature on cut cells (mixed signs across corners/quad points)
    x_corners = np.stack(
        [
            cx_idx * h,
            (cx_idx + 1) * h,
            (cx_idx + 1) * h,
            cx_idx * h,
        ],
        axis=-1,
    )
    y_corners = np.stack(
        [
            cy_idx * hy,
            cy_idx * hy,
            (cy_idx + 1) * hy,
            (cy_idx + 1) * hy,
        ],
        axis=-1,
    )
    phi_c = geometry.phi(x_corners, y_corners)
    has_in = (phi_c < 0.0).any(axis=-1) | (phi_q < 0.0).any(axis=-1)
    has_out = (phi_c >= 0.0).any(axis=-1) | (phi_q >= 0.0).any(axis=-1)
    cut_mask = has_in & has_out

    # Compute exact fluid polygons and degree-4 triangle quadrature on cut cells
    cell_alpha = (inside_q * qw[None, None, :]).sum(axis=-1)
    cut_quad_cache = {}
    cut_indices = np.argwhere(cut_mask)
    for j, i in cut_indices:
        poly = _clip_square_by_levelset(i * h, j * hy, h, hy, phi_c[j, i])
        xs, ys, ws, area = _polygon_quadrature(poly)
        a_val = area / (h * hy)
        if a_val <= 1e-14:
            cell_alpha[j, i] = 0.0
            cut_mask[j, i] = False
        else:
            cell_alpha[j, i] = a_val
            cut_quad_cache[(int(j), int(i))] = (xs, ys, ws, a_val)

    # Optionally enforce an extreme sliver ratio on the smallest cut cell for stress testing
    forced_sliver_cells = set()
    if force_sliver_alpha is not None and len(cut_quad_cache) > 0:
        pos_cuts = [(cell_alpha[j, i], j, i) for (j, i) in cut_quad_cache.keys()]
        pos_cuts.sort()
        _, js, is_ = pos_cuts[0]
        xs, ys, ws, a_old = cut_quad_cache[(js, is_)]
        cut_quad_cache[(js, is_)] = (xs, ys, ws * (force_sliver_alpha / a_old), force_sliver_alpha)
        cell_alpha[js, is_] = force_sliver_alpha
        forced_sliver_cells.add((js, is_))

    active_cells = cell_alpha > 0.0
    well_cells = cell_alpha >= alpha_thresh
    if not np.any(well_cells):
        raise ValueError("No well-posed cells in cut geometry; relax offset or alpha_thresh.")

    # Diffusion tensor on standard quad points
    kxx_q, kxy_q, kyy_q, kappa_q = _diffusion_tensor(
        xq, yq, anisotropy, angle, contrast, hetero_seed=hetero_seed, kappa_fn=kappa_fn
    )
    kappa_cell = kappa_q.mean(axis=-1)

    # Assemble raw stiffness A_raw, mass M_raw, and load f_raw over active cells
    # Global node index: node(i, j) = j * (nx + 1) + i
    n_grid_nodes = (nx + 1) * (ny + 1)
    active_list = np.argwhere(active_cells)  # (n_act, 2) as (j, i)
    n_act = len(active_list)

    # Vectorized assembly for full interior cells, accurate sub-quadrature for cut cells
    rows = np.empty((n_act, 16), dtype=np.int64)
    cols = np.empty((n_act, 16), dtype=np.int64)
    a_vals = np.empty((n_act, 16), dtype=np.float64)
    m_vals = np.empty((n_act, 16), dtype=np.float64)
    f_raw_grid = np.zeros(n_grid_nodes, dtype=np.float64)

    # Track node incident volume fractions & cut membership
    node_vol_sum = np.zeros(n_grid_nodes, dtype=np.float64)
    node_vol_cnt = np.zeros(n_grid_nodes, dtype=np.float64)
    node_is_cut = np.zeros(n_grid_nodes, dtype=np.float64)
    node_is_well = np.zeros(n_grid_nodes, dtype=bool)

    for idx_e, (j, i) in enumerate(active_list):
        n0 = j * (nx + 1) + i
        n1 = n0 + 1
        n2 = n0 + (nx + 1) + 1
        n3 = n0 + (nx + 1)
        enodes = np.array([n0, n1, n2, n3], dtype=np.int64)
        alpha = cell_alpha[j, i]

        node_vol_sum[enodes] += alpha
        node_vol_cnt[enodes] += 1.0
        if cut_mask[j, i]:
            node_is_cut[enodes] = 1.0
        if well_cells[j, i]:
            node_is_well[enodes] = True

        if not cut_mask[j, i]:
            # Full cell: standard quad_order x quad_order Gauss quadrature
            w = qw * (h * hy)
            kx = kxx_q[j, i]
            kxy = kxy_q[j, i]
            ky = kyy_q[j, i]
            # Ke[a, b] = sum_q w_q * (dNdx[q,a]*(kx*dNdx[q,b]+kxy*dNdy[q,b]) + dNdy[q,a]*(kxy*dNdx[q,b]+ky*dNdy[q,b]))
            gx = dN_dx_q * (kx[:, None] * w[:, None]) + dN_dy_q * (kxy[:, None] * w[:, None])
            gy = dN_dx_q * (kxy[:, None] * w[:, None]) + dN_dy_q * (ky[:, None] * w[:, None])
            Ke = dN_dx_q.T @ gx + dN_dy_q.T @ gy
            Me = N_q.T @ (N_q * w[:, None])
            if rhs_fn is not None:
                fq = rhs_fn(xq[j, i], yq[j, i])
            else:
                fq = np.ones(nq, dtype=np.float64)
            fe = N_q.T @ (fq * w)
        else:
            xs, ys, w, _ = cut_quad_cache[(int(j), int(i))]
            xi_loc = (xs - i * h) / h
            eta_loc = (ys - j * hy) / hy
            Ns, dNs_dxi, dNs_deta = _q1_shape_and_grad(xi_loc, eta_loc)
            dNs_dx = dNs_dxi / h
            dNs_dy = dNs_deta / hy
            kx, kxy, ky, _ = _diffusion_tensor(
                xs, ys, anisotropy, angle, contrast, hetero_seed=hetero_seed, kappa_fn=kappa_fn
            )
            gx = dNs_dx * (kx[:, None] * w[:, None]) + dNs_dy * (kxy[:, None] * w[:, None])
            gy = dNs_dx * (kxy[:, None] * w[:, None]) + dNs_dy * (ky[:, None] * w[:, None])
            Ke = dNs_dx.T @ gx + dNs_dy.T @ gy
            Me = Ns.T @ (Ns * w[:, None])
            if rhs_fn is not None:
                fq = rhs_fn(xs, ys)
            else:
                fq = np.ones_like(xs, dtype=np.float64)
            fe = Ns.T @ (fq * w)

        # Symmetrize floating-point roundoff
        Ke = 0.5 * (Ke + Ke.T)
        Me = 0.5 * (Me + Me.T)
        rr, cc = np.meshgrid(enodes, enodes, indexing="ij")
        rows[idx_e] = rr.ravel()
        cols[idx_e] = cc.ravel()
        a_vals[idx_e] = Ke.ravel()
        m_vals[idx_e] = Me.ravel()
        f_raw_grid[enodes] += fe

    # Compress to active raw DOFs
    active_node_mask = node_vol_cnt > 0.0
    raw_grid_ids = np.flatnonzero(active_node_mask)
    n_raw = len(raw_grid_ids)
    grid_to_raw = np.full(n_grid_nodes, -1, dtype=np.int64)
    grid_to_raw[raw_grid_ids] = np.arange(n_raw, dtype=np.int64)

    r_raw = grid_to_raw[rows.ravel()]
    c_raw = grid_to_raw[cols.ravel()]
    A_raw_neumann = sp.coo_matrix((a_vals.ravel(), (r_raw, c_raw)), shape=(n_raw, n_raw)).tocsr()
    M_raw = sp.coo_matrix((m_vals.ravel(), (r_raw, c_raw)), shape=(n_raw, n_raw)).tocsr()
    A_raw_neumann = 0.5 * (A_raw_neumann + A_raw_neumann.T)
    M_raw = 0.5 * (M_raw + M_raw.T)
    f_raw = f_raw_grid[raw_grid_ids]

    raw_i = raw_grid_ids % (nx + 1)
    raw_j = raw_grid_ids // (nx + 1)
    raw_coords = np.stack([raw_i * h, raw_j * hy], axis=-1)

    # Identify well-posed root DOFs vs ill-posed sliver DOFs
    well_mask_raw = node_is_well[raw_grid_ids]
    root_raw_ids = np.flatnonzero(well_mask_raw)
    sliver_raw_ids = np.flatnonzero(~well_mask_raw)
    n_dof = len(root_raw_ids)
    raw_to_agg = np.full(n_raw, -1, dtype=np.int64)
    raw_to_agg[root_raw_ids] = np.arange(n_dof, dtype=np.int64)

    # Build exact polynomial-preserving cut-cell aggregation operator E: (n_raw, n_dof)
    # Every root DOF maps identically; every sliver DOF extrapolates bilinearly from its
    # nearest well-posed root cell (exact constant + linear polynomial preservation).
    well_cell_list = np.argwhere(well_cells)  # (n_well_cells, 2) as (j, i)
    well_cell_centers = np.stack(
        [(well_cell_list[:, 1] + 0.5) * h, (well_cell_list[:, 0] + 0.5) * hy], axis=-1
    )

    e_rows = list(root_raw_ids)
    e_cols = list(np.arange(n_dof, dtype=np.int64))
    e_vals = [1.0] * n_dof

    for s_raw in sliver_raw_ids:
        pt = raw_coords[s_raw]
        dists = np.sum((well_cell_centers - pt[None, :]) ** 2, axis=-1)
        best_c = int(np.argmin(dists))
        cj, ci = int(well_cell_list[best_c, 0]), int(well_cell_list[best_c, 1])
        xi_ext = (pt[0] - ci * h) / h
        eta_ext = (pt[1] - cj * hy) / hy
        weights, _, _ = _q1_shape_and_grad(np.array([xi_ext]), np.array([eta_ext]))
        weights = weights[0]
        n0 = cj * (nx + 1) + ci
        root_gnodes = [n0, n0 + 1, n0 + (nx + 1) + 1, n0 + (nx + 1)]
        for gn, w_val in zip(root_gnodes, weights):
            agg_col = int(raw_to_agg[grid_to_raw[gn]])
            assert agg_col >= 0, "Well-posed cell corner must be a root DOF"
            if abs(w_val) > 1e-15:
                e_rows.append(int(s_raw))
                e_cols.append(agg_col)
                e_vals.append(float(w_val))

    E = sp.coo_matrix((e_vals, (e_rows, e_cols)), shape=(n_raw, n_dof)).tocsr()

    # Exact structure-preserving Galerkin restriction: A = E^T A_raw E, M = E^T M_raw E
    A_neumann = (E.T @ A_raw_neumann @ E).tocsr()
    M_agg = (E.T @ M_raw @ E).tocsr()
    A_neumann = 0.5 * (A_neumann + A_neumann.T)
    M_agg = 0.5 * (M_agg + M_agg.T)
    b_agg = E.T @ f_raw

    A_sys = (A_neumann + sigma * M_agg).tocsr() if sigma > 0.0 else A_neumann.copy()
    A_raw_sys = (A_raw_neumann + sigma * M_raw).tocsr() if sigma > 0.0 else A_raw_neumann.copy()

    agg_grid_ids = raw_grid_ids[root_raw_ids]
    agg_i = agg_grid_ids % (nx + 1)
    agg_j = agg_grid_ids // (nx + 1)
    coords = np.stack([agg_i * h, agg_j * hy], axis=-1)
    grid_ij = np.stack([agg_i, agg_j], axis=-1)
    dof_vol_frac = node_vol_sum[agg_grid_ids] / np.maximum(node_vol_cnt[agg_grid_ids], 1.0)
    dof_is_cut = node_is_cut[agg_grid_ids]

    # Boundary conditions on outer box edges
    on_outer = (agg_i == 0) | (agg_i == nx) | (agg_j == 0) | (agg_j == ny)
    raw_on_outer = (raw_i == 0) | (raw_i == nx) | (raw_j == 0) | (raw_j == ny)
    u_exact = u_exact_fn(coords[:, 0], coords[:, 1]) if u_exact_fn is not None else None

    dof_is_dirichlet = np.zeros(n_dof, dtype=bool)
    if dirichlet_bc in ("outer", "mms"):
        dof_is_dirichlet = on_outer
        g_bc = u_exact if (dirichlet_bc == "mms" and u_exact is not None) else np.zeros(n_dof)
        # Symmetric Dirichlet lifting: preserve SPD structure cleanly!
        A_sys, b_agg = _apply_symmetric_dirichlet(A_sys, b_agg, dof_is_dirichlet, g_bc)
        # Same on raw system for apples-to-apples conditioning comparison
        g_raw = (
            u_exact_fn(raw_coords[:, 0], raw_coords[:, 1])
            if (dirichlet_bc == "mms" and u_exact_fn is not None)
            else np.zeros(n_raw)
        )
        A_raw_sys, _ = _apply_symmetric_dirichlet(A_raw_sys, f_raw.copy(), raw_on_outer, g_raw)
    elif dirichlet_bc == "neumann":
        if sigma <= 0.0:
            # Tiny regularization only if caller explicitly asks for pure Neumann solve
            pass
    else:
        raise ValueError(f"Unknown dirichlet_bc mode: {dirichlet_bc}")

    pos_alphas = cell_alpha[active_cells]
    min_sliver = float(pos_alphas.min()) if len(pos_alphas) > 0 else 1.0

    return CutCellProblem(
        nx=nx,
        ny=ny,
        h=h,
        geometry=geometry,
        anisotropy=anisotropy,
        angle=angle,
        contrast=contrast,
        A=A_sys.tocsr(),
        M=M_agg.tocsr(),
        A_neumann=A_neumann.tocsr(),
        b=b_agg,
        A_raw=A_raw_sys.tocsr(),
        M_raw=M_raw.tocsr(),
        E=E,
        coords=coords,
        raw_coords=raw_coords,
        grid_ij=grid_ij,
        dof_vol_frac=dof_vol_frac,
        dof_is_cut=dof_is_cut,
        dof_is_dirichlet=dof_is_dirichlet,
        cell_alpha=cell_alpha,
        min_sliver_alpha=min_sliver,
        n_sliver_nodes=len(sliver_raw_ids),
        u_exact=u_exact,
        kappa_field=kappa_cell,
    )


def _apply_symmetric_dirichlet(
    A: sp.csr_matrix, b: np.ndarray, bc_mask: np.ndarray, g: np.ndarray
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """Enforce u[bc] = g[bc] while preserving exact symmetry and positive definiteness."""
    n = A.shape[0]
    bc_idx = np.flatnonzero(bc_mask)
    if len(bc_idx) == 0:
        return A, b

    diag_scale = float(np.median(A.diagonal()[~bc_mask])) if np.any(~bc_mask) else 1.0
    if diag_scale <= 0.0:
        diag_scale = 1.0

    # Shift RHS for nonzero boundary values: b_free -= A_free,bc * g_bc
    g_vec = np.zeros(n, dtype=np.float64)
    g_vec[bc_idx] = g[bc_idx]
    b_out = b - A @ g_vec

    # Zero out rows and columns of bc_idx, put diag_scale on diagonal
    keep = (~bc_mask).astype(np.float64)
    D_keep = sp.diags(keep, format="csr")
    A_free = D_keep @ A @ D_keep
    bc_diag = np.zeros(n, dtype=np.float64)
    bc_diag[bc_idx] = diag_scale
    A_out = (A_free + sp.diags(bc_diag, format="csr")).tocsr()
    A_out.eliminate_zeros()
    b_out[bc_idx] = diag_scale * g[bc_idx]
    return A_out, b_out
