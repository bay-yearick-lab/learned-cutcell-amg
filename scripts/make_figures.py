"""Regenerate every README figure from the trained model and results/benchmark_results.json.

Usage: PYTHONPATH=src .venv/bin/python scripts/make_figures.py [hero cycle operators robustness scaling inverse conditioning card]
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse.linalg as spla
import torch
from matplotlib.collections import LineCollection
from matplotlib.transforms import Affine2D
from scipy.interpolate import griddata

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem
from learned_cutcell_amg.learned_amg import (
    StructurePreservingAMGNet,
    build_base_sa_prolongator,
    extract_prolongator_graph,
)
from learned_cutcell_amg.solvers import build_classical_aggregates, estimate_spectral_radius

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"

# ----------------------------------------------------------------------------
# Visual system
# ----------------------------------------------------------------------------
INK = "#1B2A41"
MUTED = "#5B6779"
FAINT = "#8A94A6"
RULE = "#E6E9EF"
PAPER = "#FFFFFF"

TEAL = "#0F9D8A"       # learned hierarchy (ours)
TEAL_DARK = "#0B7A6B"
AMBER = "#E09A2B"      # smoothed aggregation (strongest classical baseline)
AMBER_DARK = "#A8680F"
SLATE = "#3D5A80"      # unsmoothed aggregation
GRAY = "#B4BCC8"       # Jacobi-PCG
CORAL = "#E07A5F"

NIGHT = "#0B1322"
NIGHT_2 = "#13213A"
MIST = "#AEB9CB"
GLOW = "#5EE3C9"
GOLD = "#F4B860"

# Diverging map for signed error fields: deep blue <- neutral gray -> brick (avoids the series hues).
CMAP_ERR = mcolors.LinearSegmentedColormap.from_list(
    "err", ["#14284A", "#2F5487", "#8FA7C6", "#F2F3F5", "#D9A090", "#B0563C", "#5E2416"]
)
CMAP_SLATE = mcolors.LinearSegmentedColormap.from_list(
    "slate_seq", ["#FFFFFF", "#DCE4EE", "#9DB2CC", "#5A7AA3", "#2E4A70", "#14243C"]
)
# Same polarity on the night background: teal <- night -> gold.
CMAP_ERR_NIGHT = mcolors.LinearSegmentedColormap.from_list(
    "err_night", ["#7FF0DA", "#1FA88F", "#1A4F66", "#1B2B45", "#6A4A26", "#C98A33", "#FFD08A"]
)
# Single-hue sequential map (magnitude): paper -> teal -> deep ink-teal.
CMAP_TEAL = mcolors.LinearSegmentedColormap.from_list(
    "teal_seq", ["#FFFFFF", "#D4EFEA", "#7CCDBE", "#0F9D8A", "#0A5F57", "#0B2F33"]
)
CMAP_WARM = mcolors.LinearSegmentedColormap.from_list(
    "warm_seq", ["#FBF7F0", "#F3DDB5", "#E5AE5E", "#C4782A", "#7A4515", "#2E2216"]
)


def set_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "font.family": "Lato",
            "font.size": 10.5,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Lato",
            "mathtext.it": "Lato:italic",
            "mathtext.bf": "Lato:bold",
            "mathtext.fallback": "stixsans",
            "axes.edgecolor": "#C9CFD9",
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK,
            "axes.labelsize": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": RULE,
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": MUTED,
            "ytick.labelcolor": MUTED,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "xtick.major.pad": 5,
            "ytick.major.pad": 5,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
        }
    )


def load_model() -> StructurePreservingAMGNet:
    model = StructurePreservingAMGNet().double()
    model.load_state_dict(torch.load(ROOT / "results/learned_amg.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model


class TwoBodyGeometry(CutGeometry):
    """Union of an inclined ellipse and a circle (fluid outside both)."""

    def phi(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        (cx, cy, rx, ry, ang), (qx, qy, r) = self.params
        ca, sa = np.cos(ang), np.sin(ang)
        xr = ca * (x - cx) + sa * (y - cy)
        yr = -sa * (x - cx) + ca * (y - cy)
        p1 = 1.0 - np.sqrt((xr / rx) ** 2 + (yr / ry) ** 2 + 1e-30)
        p2 = 1.0 - np.sqrt((x - qx) ** 2 + (y - qy) ** 2 + 1e-30) / r
        return np.maximum(p1, p2)


def boundary_curves(geom: CutGeometry, n: int = 360) -> list[np.ndarray]:
    t = np.linspace(0.0, 2.0 * np.pi, n)
    if isinstance(geom, TwoBodyGeometry):
        (cx, cy, rx, ry, ang), (qx, qy, r) = geom.params
        ell = np.c_[cx + rx * np.cos(t) * np.cos(ang) - ry * np.sin(t) * np.sin(ang),
                    cy + rx * np.cos(t) * np.sin(ang) + ry * np.sin(t) * np.cos(ang)]
        return [ell, np.c_[qx + r * np.cos(t), qy + r * np.sin(t)]]
    if geom.kind == "ellipse":
        cx, cy, rx, ry, ang = geom.params
        return [np.c_[cx + rx * np.cos(t) * np.cos(ang) - ry * np.sin(t) * np.sin(ang),
                      cy + rx * np.cos(t) * np.sin(ang) + ry * np.sin(t) * np.cos(ang)]]
    if geom.kind == "circle":
        cx, cy, r = geom.params
        return [np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]]
    return []


def field_image(prob, u: np.ndarray, res: int = 480) -> np.ndarray:
    """Interpolate a nodal Q1 field (aggregated DOFs) onto a pixel grid; NaN inside the body."""
    u_raw = prob.E @ u
    xs = (np.arange(res) + 0.5) / res
    X, Y = np.meshgrid(xs, xs)
    Z = griddata(prob.raw_coords, u_raw, (X, Y), method="linear")
    Z[prob.geometry.phi(X, Y) > 0.0] = np.nan
    return Z


@dataclass
class Hierarchy:
    prob: object
    A: object
    P_ai: object
    M: object
    poly: np.ndarray
    P_sa: object
    agg_id: np.ndarray
    n_coarse: int
    cx: np.ndarray
    cy: np.ndarray


def build_hierarchy(prob, model, coarsen: int = 4) -> Hierarchy:
    A = prob.A.tocsr()
    g = extract_prolongator_graph(prob, coarsen_factor=coarsen, smooth_passes=2)
    P_ai, M, poly = model.export_operators_scipy(g, A)
    _, _, P0 = build_classical_aggregates(prob.grid_ij, coarsen_factor=coarsen)
    P_sa, _ = build_base_sa_prolongator(A, P0, prob.dof_is_dirichlet, smooth_passes=1)
    cnt = np.bincount(g.agg_id, minlength=g.n_coarse).astype(float)
    cx = np.bincount(g.agg_id, weights=prob.coords[:, 0], minlength=g.n_coarse) / np.maximum(cnt, 1)
    cy = np.bincount(g.agg_id, weights=prob.coords[:, 1], minlength=g.n_coarse) / np.maximum(cnt, 1)
    return Hierarchy(prob, A, P_ai.tocsr(), M.tocsr(), poly, P_sa.tocsr(), g.agg_id, g.n_coarse, cx, cy)


def sa_chebyshev_weights(A) -> np.ndarray:
    """Chebyshev (nu = 2) Jacobi weights used by the SA-AMG baseline in the benchmark."""
    inv_d = 1.0 / A.diagonal()
    rho = estimate_spectral_radius(A, inv_d)
    lmax, lmin = 1.05 * rho, 0.105 * rho
    k = np.arange(1, 3)
    return 1.0 / (0.5 * (lmax + lmin) + 0.5 * (lmax - lmin) * np.cos((2 * k - 1) * np.pi / 4))


def two_level_error_operator(A, P, smooth):
    """Return e -> (post) (I - P A_c^{-1} P^T A) (pre) e for a symmetric two-level cycle."""
    Ac = (P.T @ A @ P).tocsc()
    Ac = 0.5 * (Ac + Ac.T)
    solve = spla.factorized(Ac)

    def cycle(e: np.ndarray, stages: bool = False):
        e1 = smooth(e, forward=True)
        e2 = e1 - P @ solve(P.T @ (A @ e1))
        e3 = smooth(e2, forward=False)
        return (e1, e2, e3) if stages else e3

    return cycle, solve


def make_smoothers(h: Hierarchy):
    A = h.A
    inv_d = 1.0 / A.diagonal()
    w_sa = sa_chebyshev_weights(A)

    def smooth_sa(e, forward=True):
        for wk in (w_sa if forward else w_sa[::-1]):
            e = e - wk * inv_d * (A @ e)
        return e

    def smooth_ai(e, forward=True):
        for wk in (h.poly if forward else h.poly[::-1]):
            e = e - wk * (h.M @ (A @ e))
        return e

    return smooth_sa, smooth_ai


# ----------------------------------------------------------------------------
# Isometric drawing helpers
# ----------------------------------------------------------------------------
@dataclass
class Iso:
    ox: float
    oy: float
    scale: float
    cos_t: float = float(np.cos(np.deg2rad(30.0)))
    sin_t: float = 0.40
    theta: float = 0.0  # in-plane rotation about the plane centre (for animation)

    def _rot(self, x, y):
        c, s = np.cos(self.theta), np.sin(self.theta)
        xr = 0.5 + c * (np.asarray(x) - 0.5) - s * (np.asarray(y) - 0.5)
        yr = 0.5 + s * (np.asarray(x) - 0.5) + c * (np.asarray(y) - 0.5)
        return xr, yr

    def __call__(self, x, y, z=0.0):
        xr, yr = self._rot(x, y)
        X = self.ox + self.scale * self.cos_t * (xr - yr)
        Y = self.oy + self.scale * self.sin_t * (xr + yr) + z
        return X, Y

    def affine(self, z: float) -> Affine2D:
        """Affine map taking unit-square image coordinates to the projected plane at height z."""
        c, s = np.cos(self.theta), np.sin(self.theta)
        R = np.array([[c, -s, 0.5 - 0.5 * c + 0.5 * s], [s, c, 0.5 - 0.5 * s - 0.5 * c], [0, 0, 1]])
        k = self.scale
        Pm = np.array([[k * self.cos_t, -k * self.cos_t, self.ox], [k * self.sin_t, k * self.sin_t, self.oy + z], [0, 0, 1]])
        return Affine2D(Pm @ R)


def draw_plane_image(ax, iso: Iso, z: float, rgba: np.ndarray, zorder: float) -> None:
    im = ax.imshow(rgba, origin="lower", extent=[0, 1, 0, 1], interpolation="bilinear", zorder=zorder)
    im.set_transform(iso.affine(z) + ax.transData)


_IMG_CACHE: dict = {}


def draw_hierarchy(ax, h: Hierarchy, e_fine: np.ndarray, e_coarse: np.ndarray, iso: Iso, z_gap: float,
                   fan_nodes: list[int], res: int = 520, lw_scale: float = 1.0) -> None:
    """Draw the fine level (field + mesh + cut boundary), learned P_theta fans, and the coarse level."""
    prob = h.prob
    nx = prob.nx
    vmax = float(np.nanpercentile(np.abs(e_fine), 97.0))
    norm = mcolors.Normalize(-vmax, vmax)

    # Fine plane: base slab, field, mesh, boundary.
    slab = np.array([iso(0, 0), iso(1, 0), iso(1, 1), iso(0, 1)])
    ax.add_patch(plt.Polygon(slab, closed=True, facecolor="#0F1A2C", edgecolor="#2A3B57", lw=0.8 * lw_scale, zorder=1))
    key = (id(e_fine), res)
    if key not in _IMG_CACHE:
        _IMG_CACHE[key] = field_image(prob, e_fine, res)
    Z = _IMG_CACHE[key]
    rgba = CMAP_ERR_NIGHT(norm(np.nan_to_num(Z)))
    rgba[..., 3] = np.where(np.isnan(Z), 0.0, 1.0)
    draw_plane_image(ax, iso, 0.0, rgba, zorder=2)
    segs = []
    for k in range(nx + 1):
        t = k / nx
        segs.append(np.array([iso(t, 0), iso(t, 1)]).squeeze())
        segs.append(np.array([iso(0, t), iso(1, t)]).squeeze())
    ax.add_collection(LineCollection(segs, colors="#FFFFFF", linewidths=0.25 * lw_scale, alpha=0.10, zorder=3))
    for cur in boundary_curves(prob.geometry):
        X, Y = iso(cur[:, 0], cur[:, 1])
        ax.fill(X, Y, facecolor="#0D1626", edgecolor="none", zorder=3.5)
        ax.plot(X, Y, color="#E8EEF6", lw=1.1 * lw_scale, zorder=4)

    # Learned prolongation fans: coarse node J -> fine nodes i with P_theta[i, J] != 0.
    Pc = h.P_ai.tocsc()
    fan_segs, fan_alpha, dots = [], [], []
    for J in fan_nodes:
        col = Pc.getcol(J)
        rows, vals = col.indices, col.data
        vals_n = np.clip(vals / max(vals.max(), 1e-12), 0, 1)
        top = iso(h.cx[J], h.cy[J], z_gap)
        for i, v in zip(rows, vals_n):
            if v < 0.04:
                continue
            bx, by = iso(prob.coords[i, 0], prob.coords[i, 1], 0.0)
            fan_segs.append(np.array([top, (bx, by)], dtype=float))
            fan_alpha.append(0.08 + 0.55 * v)
            dots.append((bx, by, v))
    if fan_segs:
        cols = np.zeros((len(fan_alpha), 4))
        cols[:, :3] = mcolors.to_rgb(GLOW)
        cols[:, 3] = fan_alpha
        ax.add_collection(LineCollection(fan_segs, colors=cols, linewidths=0.55 * lw_scale, zorder=5))
        d = np.array(dots)
        ax.scatter(d[:, 0], d[:, 1], s=(2 + 10 * d[:, 2]) * lw_scale, color=GLOW, alpha=0.9, lw=0, zorder=5.5)

    # Faint vertical guides joining the two levels at the plane corners.
    for cx_, cy_ in [(0, 0), (1, 0), (0, 1)]:
        xa, ya = iso(cx_, cy_, 0.0)
        xb, yb = iso(cx_, cy_, z_gap)
        ax.plot([xa, xb], [ya, yb], color="#4A5F82", lw=0.6 * lw_scale, ls=(0, (1.5, 2.5)), zorder=1.5)

    # Coarse plane: one tile per aggregate, coloured by the coarse correction coefficient.
    slab_c = np.array([iso(0, 0, z_gap), iso(1, 0, z_gap), iso(1, 1, z_gap), iso(0, 1, z_gap)])
    ax.add_patch(plt.Polygon(slab_c, closed=True, facecolor=(0.06, 0.10, 0.17, 0.55), edgecolor="#3A4D6C",
                             lw=0.8 * lw_scale, zorder=6))
    c = 4
    nb = int(np.ceil((nx + 1) / c))
    blk = np.full((nb + 1, nb + 1), -1)
    for idx in range(prob.coords.shape[0]):
        i, j = int(prob.grid_ij[idx, 0] // c), int(prob.grid_ij[idx, 1] // c)
        if blk[j, i] < 0:
            blk[j, i] = h.agg_id[idx]
    xs = (np.arange(res) + 0.5) / res
    X, Y = np.meshgrid(xs, xs)
    bi = np.minimum((X * nx / c).astype(int), nb)
    bj = np.minimum((Y * nx / c).astype(int), nb)
    agg_map = blk[bj, bi]
    fx = (X * nx / c) % 1.0
    fy = (Y * nx / c) % 1.0
    gap = 0.08
    inside_tile = (fx > gap) & (fx < 1 - gap) & (fy > gap) & (fy < 1 - gap)
    vals = np.where(agg_map >= 0, e_coarse[np.maximum(agg_map, 0)], 0.0)
    rgba_c = CMAP_ERR_NIGHT(norm(vals))
    alpha = np.where((agg_map >= 0) & inside_tile & (prob.geometry.phi(X, Y) <= 0.0), 0.94, 0.0)
    rgba_c[..., 3] = alpha
    draw_plane_image(ax, iso, z_gap, rgba_c, zorder=7)
    for cur in boundary_curves(prob.geometry):
        Xb, Yb = iso(cur[:, 0], cur[:, 1], z_gap)
        ax.plot(Xb, Yb, color="#E8EEF6", lw=0.7 * lw_scale, alpha=0.55, zorder=7.5)

    # Coarse nodes; fan sources emphasised.
    Xc, Yc = iso(h.cx, h.cy, z_gap)
    ax.scatter(Xc, Yc, s=5 * lw_scale, color="#E8EEF6", alpha=0.75, lw=0, zorder=8)
    for J in fan_nodes:
        xj, yj = iso(h.cx[J], h.cy[J], z_gap)
        ax.scatter([xj], [yj], s=80 * lw_scale, color=GLOW, alpha=0.25, lw=0, zorder=8.5)
        ax.scatter([xj], [yj], s=20 * lw_scale, color="#FFFFFF", edgecolor=GLOW, lw=1.0 * lw_scale, zorder=9)


def hero_problem(model, nx: int = 64):
    geom = TwoBodyGeometry("custom", ((0.36, 0.60, 0.17, 0.085, 0.62), (0.70, 0.30, 0.105)))
    prob = assemble_cutcell_problem(nx=nx, geometry=geom, anisotropy=50.0, angle=0.62, force_sliver_alpha=1e-5)
    h = build_hierarchy(prob, model)
    _, smooth_ai = make_smoothers(h)
    rng = np.random.default_rng(11)
    e = rng.standard_normal(h.A.shape[0])
    e[prob.dof_is_dirichlet] = 0.0
    for _ in range(14):
        e = smooth_ai(e)
    e /= np.max(np.abs(e))
    _, solve = two_level_error_operator(h.A, h.P_ai, smooth_ai)
    e_c = solve(h.P_ai.T @ (h.A @ e))
    return h, e, e_c


def pick_fan_nodes(h: Hierarchy, targets) -> list[int]:
    return [int(np.argmin((h.cx - tx) ** 2 + (h.cy - ty) ** 2)) for tx, ty in targets]


def make_hero(res: dict, model, out: Path) -> None:
    set_style()
    W, H = 16.0, 5.6
    fig = plt.figure(figsize=(W, H), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Background: night gradient with a soft light pool behind the hierarchy.
    yy, xx = np.mgrid[0:1:200j, 0:1:600j]
    pool = np.exp(-(((xx - 0.71) / 0.30) ** 2 + ((yy - 0.52) / 0.55) ** 2))
    base = np.array(mcolors.to_rgb(NIGHT))
    lift = np.array(mcolors.to_rgb(NIGHT_2))
    bg = base[None, None, :] + (lift - base)[None, None, :] * pool[..., None]
    ax.imshow(bg, extent=[0, W, 0, H], origin="lower", aspect="auto", zorder=0, interpolation="bicubic")

    h, e, e_c = hero_problem(model)
    iso = Iso(ox=10.75, oy=0.42, scale=3.05)
    z_gap = 2.30
    fans = pick_fan_nodes(h, [(0.22, 0.30), (0.55, 0.80), (0.86, 0.62)])
    draw_hierarchy(ax, h, e, e_c, iso, z_gap, fans)

    def label(x0, y0, text, sub):
        ax.plot([x0 + 0.15, 14.35], [y0, y0], color="#3B4E6E", lw=0.7, zorder=10)
        ax.text(14.45, y0 + 0.04, text, color="#E8EEF6", fontsize=10.5, fontweight="bold", va="bottom", ha="left", zorder=10)
        ax.text(14.45, y0 - 0.06, sub, color=MIST, fontsize=8.8, va="top", ha="left", zorder=10, linespacing=1.35)

    xr, yr = iso(1, 0, z_gap)
    label(xr, yr, "Coarse level", "16:1 aggregates\n$A_c = P_\\theta^{\\top} A P_\\theta$")
    Jr = fans[-1]
    xf0, yf0 = iso(1, 0, 0.0)
    ylab = 0.5 * (iso(1, 0, z_gap)[1] + yf0)
    xm, _ = iso(h.cx[Jr], h.cy[Jr], 0.0)
    label(xm + 0.04, ylab, "Learned $P_\\theta$", "exact partition\nof unity")
    xf, yf = iso(1, 0, 0.0)
    label(xf, yf, "Fine level", "cut-cell $Q_1$, $\\gamma = 50$\nslivers to $10^{-5}$")

    x0 = 0.95
    ax.text(x0, 4.55, "ALGEBRAIC MULTIGRID  ·  CUT-CELL PDEs  ·  GPU", color=GLOW, fontsize=10.0,
            fontweight="bold", ha="left", va="center", zorder=10)
    ax.text(x0 - 0.04, 3.95, "Learned Cut-Cell AMG", color="#FFFFFF", fontsize=38, fontweight="black",
            ha="left", va="center", zorder=10)
    ax.text(x0, 3.38, "A structure-preserving learned two-level preconditioner\nfor embedded-boundary elliptic PDEs, "
            "with GPU kernels\nin NVIDIA Warp and adjoints in JAX and PyTorch.",
            color=MIST, fontsize=13.0, ha="left", va="top", linespacing=1.45, zorder=10)

    summ = res["unseen_25_summary"]
    big = res["mesh_scaling"][-1]
    rho = cycle_data(model)["rho"]
    stats = [
        (f"{summ['pct_reduction_vs_sa2']:.0f}%", "fewer PCG iterations than\nsame-sparsity smoothed aggregation"),
        (f"{rho['ai']:.2f}", f"two-level convergence factor\n(smoothed aggregation {rho['sa']:.2f})"),
        (f"{big['ai_gpu_ms']:.0f} ms", f"GPU solve phase, {big['n_dof']:,}\nunknowns, residual $10^{{-10}}$"),
    ]
    for k, (num, lab) in enumerate(stats):
        xs = x0 + k * 2.6
        ax.plot([xs, xs], [0.92, 1.66], color="#2C4062", lw=1.2, zorder=10)
        ax.text(xs + 0.16, 1.47, num, color="#FFFFFF", fontsize=21, fontweight="bold", ha="left", va="center", zorder=10)
        ax.text(xs + 0.16, 1.24, lab, color=MIST, fontsize=9.0, ha="left", va="top", linespacing=1.35, zorder=10)
    ax.text(x0, 0.46, "Yong Yi Bay", color="#7F8BA0", fontsize=10.0, ha="left", va="center", zorder=10)

    fig.savefig(out, dpi=200, facecolor=NIGHT)
    plt.close(fig)



# ----------------------------------------------------------------------------
# Figure: the two-level cycle at work
# ----------------------------------------------------------------------------
def panel_field(ax, prob, u, vmax, res=360, cmap=None):
    Z = field_image(prob, u, res)
    ax.imshow(Z, origin="lower", extent=[0, 1, 0, 1], cmap=cmap or CMAP_ERR, vmin=-vmax, vmax=vmax,
              interpolation="bilinear")
    for cur in boundary_curves(prob.geometry):
        ax.fill(cur[:, 0], cur[:, 1], facecolor="#F6F7F9", edgecolor=INK, lw=0.9, zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp_ in ax.spines.values():
        sp_.set_visible(True)
        sp_.set_color("#D5DAE2")
        sp_.set_linewidth(0.8)


_CYCLE: dict = {}


def cycle_data(model) -> dict:
    """Stationary two-level iteration, smoothed aggregation vs learned, on the Figure 1 problem."""
    if _CYCLE:
        return _CYCLE
    geom = CutGeometry("ellipse", (0.52, 0.48, 0.24, 0.13, 0.62))
    prob = assemble_cutcell_problem(nx=48, geometry=geom, anisotropy=50.0, angle=0.78, force_sliver_alpha=1e-5)
    h = build_hierarchy(prob, model)
    smooth_sa, smooth_ai = make_smoothers(h)
    cyc_sa, _ = two_level_error_operator(h.A, h.P_sa, smooth_sa)
    cyc_ai, _ = two_level_error_operator(h.A, h.P_ai, smooth_ai)
    A = h.A

    def anorm(v):
        return float(np.sqrt(v @ (A @ v)))

    rng = np.random.default_rng(3)
    e0 = rng.standard_normal(A.shape[0])
    e0[prob.dof_is_dirichlet] = 0.0
    n_cyc = 16
    snaps = [0, 1, 3, 6]
    hist, fields = {}, {}
    for name, cyc in [("sa", cyc_sa), ("ai", cyc_ai)]:
        e = e0.copy()
        hist[name] = [1.0]
        fields[name] = {0: e0.copy()}
        a0 = anorm(e0)
        for k in range(1, n_cyc + 1):
            e = cyc(e)
            hist[name].append(anorm(e) / a0)
            if k in snaps:
                fields[name][k] = e.copy()
    rho = {k: (v[-1] / v[-5]) ** 0.25 for k, v in hist.items()}
    _CYCLE.update(prob=prob, hist=hist, fields=fields, rho=rho, snaps=snaps, n_cyc=n_cyc)
    return _CYCLE


def make_cycle(model, out: Path):
    set_style()
    d = cycle_data(model)
    prob, hist, fields, rho, snaps, n_cyc = (d[k] for k in ("prob", "hist", "fields", "rho", "snaps", "n_cyc"))

    fig = plt.figure(figsize=(13.2, 5.0), dpi=200)
    gs = fig.add_gridspec(2, 5, width_ratios=[0.2, 1, 1, 1, 1], wspace=0.08, hspace=0.12,
                          left=0.01, right=0.62, top=0.80, bottom=0.07)
    gs_r = fig.add_gridspec(1, 1, left=0.695, right=0.985, top=0.80, bottom=0.15)
    rows = [("sa", "Smoothed\naggregation", AMBER), ("ai", "Learned\nhierarchy", TEAL)]
    for r, (name, label, col) in enumerate(rows):
        axl = fig.add_subplot(gs[r, 0])
        axl.axis("off")
        axl.add_patch(plt.Rectangle((0.80, 0.06), 0.13, 0.88, color=col, transform=axl.transAxes, clip_on=False))
        axl.text(0.42, 0.5, label.replace("\n", " "), rotation=90, ha="center", va="center", fontsize=10.5,
                 fontweight="bold", color=INK, transform=axl.transAxes)
        for c, k in enumerate(snaps):
            ax = fig.add_subplot(gs[r, c + 1])
            ref = fields["sa"][k]
            vmax = float(np.max(np.abs(ref))) * (1.0 if k == 0 else 0.85)
            panel_field(ax, prob, fields[name][k], vmax)
            ratio = hist[name][k]
            txt = "initial error" if k == 0 else f"$\\|e\\|_A$ = {ratio:.1e}".replace("e-0", "e-")
            ax.text(0.03, 0.03, txt, transform=ax.transAxes, fontsize=8.6, color=INK, ha="left", va="bottom",
                    zorder=5, bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.3", fc="white", ec="none", alpha=0.85))
            if r == 0:
                ax.set_title("start" if k == 0 else f"after {k} cycle{'s' if k > 1 else ''}", fontsize=10,
                             fontweight="normal", color=MUTED, loc="center", pad=6)

    axc = fig.add_subplot(gs_r[0, 0])
    ks = np.arange(n_cyc + 1)
    axc.semilogy(ks, hist["sa"], color=AMBER, lw=2.2, marker="o", ms=4.5, mfc="white", mew=1.4)
    axc.semilogy(ks, hist["ai"], color=TEAL, lw=2.2, marker="o", ms=4.5, mfc="white", mew=1.4)
    axc.set_xlim(0, n_cyc + 0.5)
    axc.set_ylim(min(hist["ai"]) / 3, 1.6)
    axc.set_xlabel("two-level cycles  $k$", color=MUTED)
    axc.set_ylabel("$\\|e_k\\|_A \\, / \\, \\|e_0\\|_A$", color=MUTED)
    axc.text(n_cyc, hist["sa"][-1] * 2.2, f"smoothed aggregation\n{rho['sa']:.2f} per cycle",
             color=INK, fontsize=9.5, ha="right", va="bottom", linespacing=1.3)
    axc.text(7.6, hist["ai"][7] / 9.0, f"learned hierarchy\n{rho['ai']:.2f} per cycle",
             color=INK, fontsize=9.5, ha="right", va="top", linespacing=1.3)
    gap = hist["sa"][-1] / hist["ai"][-1]
    fig.text(0.695, 0.80 + 0.012, f"Error after {n_cyc} cycles: {gap:,.0f}\u00d7 smaller", fontsize=11.5,
             fontweight="bold", color=INK, ha="left", va="bottom")

    fig.text(0.62, 0.012, "colour scale shared within each column", fontsize=8.5, color=FAINT, ha="right", va="bottom")
    fig.text(0.012, 0.95, "Two-level iteration on an anisotropic cut-cell problem", fontsize=14, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(0.012, 0.895, "Stationary two-level iteration, cut-cell ellipse, anisotropy ratio 50 rotated 45°, slivers to "
             "$\\alpha = 10^{-5}$, 48$^2$ grid unseen in training. Same initial error and the same 16:1 aggregates in both rows.",
             fontsize=10, color=MUTED, ha="left", va="center")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return rho, hist


# ----------------------------------------------------------------------------
# Figure: operator anatomy
# ----------------------------------------------------------------------------
def make_operators(model, out: Path) -> None:
    set_style()
    geom = CutGeometry("ellipse", (0.50, 0.50, 0.21, 0.13, 0.58))
    prob = assemble_cutcell_problem(nx=28, geometry=geom, anisotropy=50.0, angle=0.78, force_sliver_alpha=1e-5)
    h = build_hierarchy(prob, model)
    nx, hh = prob.nx, prob.h

    fig = plt.figure(figsize=(13.2, 4.85), dpi=200)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 0.86, 0.86, 0.95], wspace=0.10,
                          left=0.012, right=0.988, top=0.76, bottom=0.09)

    # (a) mesh, aggregates, cut cells
    ax = fig.add_subplot(gs[0, 0])
    alpha = prob.cell_alpha
    tints = ["#E2F2EE", "#EDF0F5"]
    for j in range(nx):
        for i in range(nx):
            a = alpha[j, i]
            if a <= 0:
                continue
            base = tints[((i // 4) + (j // 4)) % 2]
            ax.add_patch(plt.Rectangle((i * hh, j * hh), hh, hh, facecolor=base, edgecolor="white", lw=0.5, zorder=1))
            if a < 1.0 - 1e-12:
                t = np.clip((np.log10(max(a, 1e-5)) + 5) / 5, 0, 1)
                colr = CMAP_WARM(0.85 - 0.6 * t)
                ax.add_patch(plt.Rectangle((i * hh, j * hh), hh, hh, facecolor=colr, edgecolor="white", lw=0.5, zorder=2))
    for k in range(0, nx + 1, 4):
        ax.plot([k * hh, k * hh], [0, 1], color=INK, lw=0.9, alpha=0.55, zorder=3)
        ax.plot([0, 1], [k * hh, k * hh], color=INK, lw=0.9, alpha=0.55, zorder=3)
    for cur in boundary_curves(geom):
        ax.fill(cur[:, 0], cur[:, 1], facecolor="white", edgecolor=INK, lw=1.4, zorder=4)
    ax.scatter(h.cx, h.cy, s=9, color=INK, zorder=5, lw=0)
    jm, im_ = np.unravel_index(np.argmin(np.where(alpha > 0, alpha, 9)), alpha.shape)
    ax.add_patch(plt.Rectangle((im_ * hh, jm * hh), hh, hh, facecolor="none", edgecolor=CORAL, lw=1.8, zorder=6))
    ax.annotate(f"sliver cell\n$\\alpha$ = {alpha[jm, im_]:.0e}".replace("e-0", "e-"),
                xy=((im_ + 0.5) * hh, (jm + 0.5) * hh), xytext=(0.80, 0.93), textcoords="axes fraction",
                fontsize=8.6, color=INK, ha="center", va="top",
                arrowprops=dict(arrowstyle="-", color=CORAL, lw=1.0), zorder=7,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    foot_a = "orange: cut cells, darker = smaller volume fraction   dots: coarse unknowns"

    # (b) coarse basis function, classical vs learned
    J = int(np.argmin((h.cx - 0.27) ** 2 + (h.cy - 0.69) ** 2))
    phis = [np.asarray(h.P_sa[:, J].toarray()).ravel(), np.asarray(h.P_ai[:, J].toarray()).ravel()]
    vmax = max(p.max() for p in phis)
    xc, yc, pad = h.cx[J], h.cy[J], 0.26
    for c, (phi, name) in enumerate(zip(phis, ["Smoothed aggregation  $P_{SA}$", "Learned  $P_\\theta$"])):
        axb = fig.add_subplot(gs[0, 1 + c])
        Z = field_image(prob, phi, 420)
        axb.imshow(np.clip(Z, 0, None), origin="lower", extent=[0, 1, 0, 1], cmap=CMAP_TEAL, vmin=0, vmax=vmax,
                   interpolation="bilinear")
        gx = (np.arange(420) + 0.5) / 420
        axb.contour(gx, gx, np.nan_to_num(Z), levels=np.linspace(0.1, 0.9, 5) * vmax, colors=INK,
                    linewidths=0.55, alpha=0.6)
        for cur in boundary_curves(geom):
            axb.fill(cur[:, 0], cur[:, 1], facecolor="white", edgecolor=INK, lw=1.3, zorder=4)
        d = 0.045
        ux, uy = -np.sin(prob.angle), np.cos(prob.angle)
        bx, by = xc - pad + 0.06, yc + pad - 0.06
        axb.annotate("", xy=(bx + d * ux, by + d * uy), xytext=(bx - d * ux, by - d * uy),
                     arrowprops=dict(arrowstyle="<|-|>,head_length=0.35,head_width=0.18", color=INK, lw=1.0))
        axb.text(bx + 0.045, by + 0.02, "strong\ndiffusion", fontsize=7.8, color=MUTED, va="center")
        axb.set_xlim(xc - pad, xc + pad)
        axb.set_ylim(yc - pad, yc + pad)
        axb.set_aspect("equal")
        axb.set_xticks([])
        axb.set_yticks([])
        axb.grid(False)
        for sp_ in axb.spines.values():
            sp_.set_visible(True)
            sp_.set_color("#D5DAE2")
        axb.set_xlabel(name, fontsize=10, color=INK, labelpad=6)
        if c == 0:
            axb_first = axb

    # (c) learned smoother row as a 3x3 stencil
    axs = fig.add_subplot(gs[0, 3])
    i_star = int(np.argmin((prob.coords[:, 0] - 0.25) ** 2 + (prob.coords[:, 1] - 0.72) ** 2))
    gi, gj = prob.grid_ij[i_star]
    row = h.M.getrow(i_star)
    dii = float(h.M[i_star, i_star])
    W = np.full((3, 3), np.nan)
    for col, val in zip(row.indices, row.data):
        di, dj = int(prob.grid_ij[col, 0] - gi), int(prob.grid_ij[col, 1] - gj)
        if abs(di) <= 1 and abs(dj) <= 1:
            W[dj + 1, di + 1] = val / np.sqrt(dii * float(h.M[col, col]))
    lim = 0.25
    for j in range(3):
        for i in range(3):
            w = W[j, i]
            centre = (i == 1 and j == 1)
            fc = INK if centre else CMAP_ERR(0.5 + 0.5 * np.clip(-w / lim, -1, 1)) if np.isfinite(w) else "#F3F4F6"
            axs.add_patch(plt.Rectangle((i + 0.05, j + 0.05), 0.9, 0.9, facecolor=fc, edgecolor="none", zorder=2))
            if np.isfinite(w):
                tc = "white" if centre or abs(w) > 0.14 else INK
                axs.text(i + 0.5, j + 0.5, f"{w:+.2f}" if not centre else "1", ha="center", va="center",
                         fontsize=13 if centre else 12, fontweight="bold", color=tc, zorder=3)
    ux, uy = -np.sin(prob.angle), np.cos(prob.angle)
    axs.annotate("", xy=(1.5 + 2.55 * ux, 1.5 + 2.55 * uy), xytext=(1.5 + 2.12 * ux, 1.5 + 2.12 * uy),
                 arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=TEAL, lw=1.4), zorder=1)
    axs.annotate("", xy=(1.5 - 2.55 * ux, 1.5 - 2.55 * uy), xytext=(1.5 - 2.12 * ux, 1.5 - 2.12 * uy),
                 arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=TEAL, lw=1.4), zorder=1)
    axs.text(-0.1, 3.42, "strong axis", color=TEAL_DARK, fontsize=8.8, ha="left", va="bottom")
    axs.text(3.3, 3.42, "blue: positive weight", color=MUTED, fontsize=8.0, ha="right", va="bottom")
    axs.set_xlim(-0.55, 3.55)
    axs.set_ylim(-0.55, 3.6)
    axs.set_aspect("equal")
    axs.axis("off")
    foot_c = "spectrum of $\\tilde S$ in [0.15, 1.85] for any input"

    for a_, t_ in [(ax, "a   Cut cells and 16:1 aggregates"), (axb_first, "b   One coarse basis function $\\phi_J$"),
                   (axs, "c   Learned smoother weights $\\tilde S_{ij}$")]:
        fig.text(a_.get_position().x0, 0.80, t_, fontsize=11.5, fontweight="bold", color=INK, ha="left", va="bottom")
    for a_, t_ in [(ax, foot_a), (axs, foot_c)]:
        fig.text(a_.get_position().x0, 0.035, t_, fontsize=8.4, color=MUTED, ha="left", va="center")
    fig.text(0.012, 0.95, "Learned operators on a cut-cell ellipse", fontsize=14, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(0.012, 0.895, "Cut-cell ellipse, anisotropy ratio 50 rotated 45°, 28$^2$ grid. The learned basis function stretches "
             "along the strong axis and wraps the boundary; the smoother couples neighbours along that axis.",
             fontsize=10, color=MUTED, ha="left", va="center")
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Result figures (from results/benchmark_results.json)
# ----------------------------------------------------------------------------
def header(fig, title: str, sub: str, x: float = 0.012) -> None:
    fig.text(x, 0.95, title, fontsize=14, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(x, 0.885, sub, fontsize=10, color=MUTED, ha="left", va="center")


def panel_title(fig, ax, text: str, y: float) -> None:
    fig.text(ax.get_position().x0, y, text, fontsize=11.5, fontweight="bold", color=INK, ha="left", va="bottom")


def end_label(ax, x, y, text, dx=0.0, dy=0.0, color=INK, ha="left", va="center", size=9.5):
    ax.annotate(text, xy=(x, y), xytext=(dx, dy), textcoords="offset points", fontsize=size, color=color,
                ha=ha, va=va, linespacing=1.25)


def make_robustness(res: dict, out: Path) -> None:
    set_style()
    cases = res["unseen_25_cases"]
    summ = res["unseen_25_summary"]
    fig = plt.figure(figsize=(13.2, 5.2), dpi=200)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.22, left=0.075, right=0.94, top=0.74, bottom=0.12)

    ax = fig.add_subplot(gs[0, 0])
    anis = sorted(set(c["anisotropy"] for c in cases))
    y, yt, ylab = 0.0, [], []
    for a in anis:
        group = sorted([c for c in cases if c["anisotropy"] == a], key=lambda c: c["sa_iters"])
        ys = []
        for c in group:
            ax.plot([c["ai_iters"], c["sa_iters"]], [y, y], color="#D3D8E0", lw=2.2, zorder=1)
            ax.scatter([c["sa_iters"]], [y], s=34, color=AMBER, edgecolor="white", lw=1.2, zorder=3)
            ax.scatter([c["ai_iters"]], [y], s=34, color=TEAL, edgecolor="white", lw=1.2, zorder=3)
            ys.append(y)
            y += 1
        yt.append(np.mean(ys))
        ylab.append(f"$\\gamma$ = {int(a)}")
        y += 0.9
    ax.set_yticks(yt)
    ax.set_yticklabels(ylab)
    ax.invert_yaxis()
    ax.set_xlim(0, 78)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("PCG iterations to relative residual $10^{-10}$", color=MUTED)
    ax.scatter([46.5], [-1.75], s=34, color=TEAL, edgecolor="white", lw=1.2, clip_on=False)
    ax.text(48.2, -1.75, "learned", fontsize=9.5, color=INK, va="center")
    ax.scatter([60.5], [-1.75], s=34, color=AMBER, edgecolor="white", lw=1.2, clip_on=False)
    ax.text(62.2, -1.75, "smoothed aggregation", fontsize=9.5, color=INK, va="center")
    panel_title(fig, ax, "Iterations per geometry, grouped by anisotropy ratio", 0.765)

    ax2 = fig.add_subplot(gs[0, 1])
    row = res["mesh_scaling"][-1]
    series = [("hist_jac", GRAY, "Jacobi", 1.6, (0, (2, 2))), ("hist_sa", AMBER, "smoothed aggregation", 2.2, "-"),
              ("hist_ai", TEAL, "learned", 2.4, "-")]
    for key, col, name, lw, ls in series:
        hst = np.asarray(row[key])[:48]
        ax2.semilogy(np.arange(len(hst)), hst, color=col, lw=lw, ls=ls)
    ax2.axhline(1e-10, color=FAINT, lw=0.9, ls=(0, (4, 3)))
    ax2.text(47, 1.6e-10, "tolerance", fontsize=8.5, color=FAINT, ha="right", va="bottom")
    ax2.set_xlim(0, 47)
    ax2.set_ylim(3e-12, 60)
    ax2.set_xlabel("PCG iteration", color=MUTED)
    ax2.set_ylabel("relative residual  $\\|r\\|_2 / \\|b\\|_2$", color=MUTED)
    end_label(ax2, row["ai_iters"], row["hist_ai"][-1], f"learned  {row['ai_iters']} it", dx=-8, dy=-12, ha="right", va="top")
    end_label(ax2, row["sa_iters"], row["hist_sa"][-1], f"smoothed aggregation  {row['sa_iters']} it", dx=-8, dy=-10,
              ha="right", va="top")
    end_label(ax2, 44, row["hist_jac"][44], f"Jacobi: {row['jacobi_iters']:,} it to converge",
              dy=-8, ha="right", va="top")
    panel_title(fig, ax2, f"Zero-shot at {row['n_dof']:,} unknowns ({row['nx']}$^2$ grid)", 0.765)

    header(fig, "25 unseen cut geometries",
           "25 unseen cut geometries (ellipses, oblique lines, wavy walls), anisotropy ratio 1 to 100, sliver cells to "
           "$\\alpha = 10^{-5}$. Trained for 31 s on eleven 24$^2$ to 28$^2$ grids.")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def kfmt(ax) -> None:
    ax.xaxis.set_major_locator(mpl.ticker.FixedLocator([2e3, 5e3, 1e4, 2e4, 5e4]))
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(1.8e3, 5.6e4)


def make_scaling(res: dict, out: Path) -> None:
    set_style()
    rows = res["mesh_scaling"]
    n = np.array([r["n_dof"] for r in rows])
    fig = plt.figure(figsize=(13.2, 5.0), dpi=200)
    gs = fig.add_gridspec(1, 2, wspace=0.55, left=0.06, right=0.80, top=0.74, bottom=0.13)

    ax = fig.add_subplot(gs[0, 0])
    for key, col, lw, ls, name in [("jacobi_iters", GRAY, 1.8, (0, (2, 2)), "Jacobi"),
                                   ("sa_iters", AMBER, 2.2, "-", "smoothed\naggregation"),
                                   ("ai_iters", TEAL, 2.4, "-", "learned")]:
        v = np.array([r[key] for r in rows])
        ax.plot(n, v, color=col, lw=lw, ls=ls, marker="o", ms=5, mfc="white", mew=1.5)
        end_label(ax, n[-1], v[-1], f"{name}  {v[-1]:,}", dx=8, dy=-4 if key == "ai_iters" else 0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(8, 2500)
    ax.set_xlabel("active unknowns", color=MUTED)
    ax.set_ylabel("PCG iterations", color=MUTED)
    kfmt(ax)
    panel_title(fig, ax, "15 to 22 iterations over a 21x larger mesh", 0.765)

    ax2 = fig.add_subplot(gs[0, 1])
    for key, col, lw, ls, name in [("jacobi_cpu_ms", GRAY, 1.8, (0, (2, 2)), "Jacobi, CPU"),
                                   ("jacobi_gpu_ms", GRAY, 2.2, "-", "Jacobi, GPU"),
                                   ("sa_cpu_ms", AMBER, 2.2, "-", "smoothed aggregation, CPU"),
                                   ("ai_cpu_ms", TEAL, 1.8, (0, (4, 2.5)), "learned, CPU"),
                                   ("ai_gpu_ms", TEAL, 2.6, "-", "learned, GPU (Warp)")]:
        v = np.array([r[key] for r in rows])
        ax2.plot(n, v, color=col, lw=lw, ls=ls, marker="o", ms=5, mfc="white", mew=1.5)
        end_label(ax2, n[-1], v[-1], f"{name}  {v[-1]:.0f} ms", dx=8,
                  dy={"ai_cpu_ms": -12, "sa_cpu_ms": 10, "jacobi_gpu_ms": 0}.get(key, 0))
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("active unknowns", color=MUTED)
    ax2.set_ylabel("solve phase (ms), setup excluded", color=MUTED)
    kfmt(ax2)
    big = rows[-1]
    panel_title(fig, ax2, f"CPU vs CPU: {big['sa_cpu_ms'] / big['ai_cpu_ms']:.1f}x faster than SA; Warp GPU: {big['ai_gpu_ms']:.0f} ms", 0.765)

    header(fig, "Zero-shot mesh scaling: trained on 24$^2$ to 28$^2$, tested to 224$^2$",
           "Same learned network, no retraining. FP64, single RTX 5060 Ti; GPU path is NVIDIA Warp CSR kernels "
           f"with zero-copy PyTorch interop, {big['gpu_mem_mb']:.0f} MB at {big['n_dof']:,} unknowns.")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def make_inverse(res: dict, out: Path) -> None:
    set_style()
    inv = res["inverse_design_jax"]
    nx_i = inv["nx"]
    K_true = np.full((nx_i, nx_i), np.nan)
    K_rec = np.full((nx_i, nx_i), np.nan)
    for j, i, kt, kr in zip(inv["cell_centers_j"], inv["cell_centers_i"], inv["kappa_true"], inv["kappa_recovered"]):
        K_true[j, i] = kt
        K_rec[j, i] = kr
    vmin, vmax = float(np.nanmin(K_true)), float(np.nanmax(K_true))
    fig = plt.figure(figsize=(13.2, 4.7), dpi=200)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.05, 1.45], wspace=0.10, left=0.012, right=0.985, top=0.74,
                          bottom=0.12)
    t = np.linspace(0, 2 * np.pi, 200)
    for c, (arr, ttl) in enumerate([(K_true, "Ground-truth $\\kappa(x)$"),
                                    (K_rec, f"Recovered: diffusivity error {100 * inv['rel_l2_kappa_error']:.0f}%, state error {inv['rel_l2_state_error']:.1e}")]):
        ax = fig.add_subplot(gs[0, c])
        im = ax.imshow(arr, origin="lower", extent=[0, 1, 0, 1], cmap=CMAP_SLATE, vmin=vmin, vmax=vmax,
                       interpolation="nearest")
        ax.fill(0.52 + 0.18 * np.cos(t), 0.48 + 0.18 * np.sin(t), facecolor="white", edgecolor=INK, lw=1.2, zorder=4)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp_ in ax.spines.values():
            sp_.set_visible(True)
            sp_.set_color("#D5DAE2")
        ax.set_aspect("equal")
        panel_title(fig, ax, ttl.replace("e-0", "e-"), 0.765)
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5, colors=MUTED)
    cb.set_label("diffusivity", color=MUTED, fontsize=9)

    ax3 = fig.add_subplot(gs[0, 3])
    pos = ax3.get_position()
    ax3.set_position([pos.x0 + 0.10, pos.y0, pos.width - 0.10, pos.height])
    L = np.asarray(inv["loss_history"])
    ax3.semilogy(np.arange(1, len(L) + 1), L, color=TEAL, lw=2.0)
    ax3.set_xlabel("Adam step", color=MUTED)
    ax3.set_ylabel("misfit objective", color=MUTED)
    ax3.set_xlim(0, len(L) + 1)
    panel_title(fig, ax3, f"80 steps in {inv['wall_time_s']:.2f} s on GPU", 0.765)
    header(fig, "Adjoint-based inverse problem on a cut domain",
           f"Recover {inv['n_elem']} cell diffusivities on a cut domain. jax.custom_vjp backward pass solves "
           f"$A^{{\\top}}\\lambda = \\partial L / \\partial u$ in O(1) memory; gradient matches finite differences to "
           f"{inv['implicit_grad_rel_err']:.1e}.".replace("e-0", "e-"))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def make_conditioning(res: dict, out: Path) -> None:
    set_style()
    cond = res["sliver_conditioning"]
    mms = res["mms"]
    fig = plt.figure(figsize=(13.2, 4.9), dpi=200)
    gs = fig.add_gridspec(1, 2, wspace=0.30, left=0.07, right=0.90, top=0.74, bottom=0.13)

    ax = fig.add_subplot(gs[0, 0])
    a = np.array([c["sliver_alpha"] for c in cond])
    raw = np.array([c["cond_raw"] for c in cond])
    agg = np.array([c["cond_agg"] for c in cond])
    ax.loglog(a, raw, color=CORAL, lw=2.2, marker="o", ms=5, mfc="white", mew=1.5)
    ax.loglog(a, agg, color=TEAL, lw=2.4, marker="o", ms=5, mfc="white", mew=1.5)
    ax.invert_xaxis()
    ax.set_ylim(10, 3e10)
    ax.set_xlabel("smallest cut-cell volume fraction $\\alpha$", color=MUTED)
    ax.set_ylabel("condition number of mass matrix", color=MUTED)
    end_label(ax, a[-1], raw[-1], f"unaggregated\n{raw[-1]:.1e}".replace("e+0", "e"), dx=8)
    end_label(ax, a[-1], agg[-1], f"aggregated $E^{{\\top}} M E$\n{agg[-1]:.1f}", dx=8)
    panel_title(fig, ax, "Sliver cells no longer set the conditioning", 0.765)

    ax2 = fig.add_subplot(gs[0, 1])
    hs = np.array(mms["hs"])
    errs = np.array(mms["errs"])
    ax2.loglog(hs, errs, color=TEAL, lw=2.4, marker="o", ms=6, mfc="white", mew=1.6)
    # slope-2 reference triangle
    x0, x1 = hs[2], hs[1]
    y0 = errs[2] * 0.42
    ax2.plot([x0, x1, x1, x0], [y0, y0, y0 * (x1 / x0) ** 2, y0], color=INK, lw=0.9)
    ax2.text(x1 * 1.05, y0 * 2.0, "2", fontsize=10, color=INK, va="center")
    ax2.text(np.sqrt(x0 * x1), y0 * 0.80, "1", fontsize=10, color=INK, ha="center", va="top")
    for k_, oo_ in enumerate(mms["orders"]):
        xm, ym = np.sqrt(hs[k_] * hs[k_ + 1]), np.sqrt(errs[k_] * errs[k_ + 1])
        end_label(ax2, xm, ym, f"order {oo_:.2f}", dx=8, dy=8, ha="left", va="bottom", size=9, color=MUTED)
    ax2.invert_xaxis()
    ax2.set_xlabel("mesh size $h$", color=MUTED)
    ax2.set_ylabel("$L^2$ error", color=MUTED)
    ax2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax2.set_xticks(hs)
    ax2.set_xticklabels([f"1/{round(1 / v)}" for v in hs])
    panel_title(fig, ax2, "Second-order convergence with slivers present", 0.765)

    orders = ", ".join(f"{o:.2f}" for o in mms["orders"])
    header(fig, "The small-cell problem",
           f"Polynomial-preserving cell aggregation $E$: conditioning independent of the smallest cut cell, manufactured-solution "
           f"$L^2$ orders {orders}, discrete flux conservation to $10^{{-16}}$.")
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Animated 400x400 card for the profile page
# ----------------------------------------------------------------------------
def make_card(model, out: Path, n_frames: int = 60) -> None:
    from PIL import Image

    set_style()
    h, e, e_c = hero_problem(model, nx=48)
    frames = []
    phases = [0.0, 2.1, 4.2]
    radii = [0.34, 0.22, 0.40]
    for f in range(n_frames):
        t = 2 * np.pi * f / n_frames
        pts = [(0.5 + r * np.cos(t + ph), 0.5 + r * np.sin(t + ph)) for r, ph in zip(radii, phases)]
        fans = pick_fan_nodes(h, pts)
        fig = plt.figure(figsize=(4, 4), dpi=200)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 4)
        ax.axis("off")
        yy, xx = np.mgrid[0:1:120j, 0:1:120j]
        pool = np.exp(-(((xx - 0.5) / 0.45) ** 2 + ((yy - 0.5) / 0.5) ** 2))
        base = np.array(mcolors.to_rgb(NIGHT))
        lift = np.array(mcolors.to_rgb(NIGHT_2))
        ax.imshow(base + (lift - base) * pool[..., None], extent=[0, 4, 0, 4], origin="lower", zorder=0)
        iso = Iso(ox=2.0, oy=0.30, scale=1.98)
        draw_hierarchy(ax, h, e, e_c, iso, 1.72, fans, res=360, lw_scale=0.6)
        fig.canvas.draw()
        img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        plt.close(fig)
        frames.append(img.resize((400, 400), Image.LANCZOS))
    pal = frames[0].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
    q[0].save(out, save_all=True, append_images=q[1:], duration=110, loop=0, optimize=True)


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    res = json.loads((ROOT / "results/benchmark_results.json").read_text())
    model = load_model()
    which = sys.argv[1:] or ["hero", "cycle", "operators", "robustness", "scaling", "inverse", "conditioning", "card"]
    if "hero" in which:
        make_hero(res, model, ASSETS / "hero.png")
    if "cycle" in which:
        rho, _ = make_cycle(model, ASSETS / "fig_cycle.png")
        print("asymptotic factors", rho)
    if "operators" in which:
        make_operators(model, ASSETS / "fig_operators.png")
    if "robustness" in which:
        make_robustness(res, ASSETS / "fig_robustness.png")
    if "scaling" in which:
        make_scaling(res, ASSETS / "fig_scaling.png")
    if "inverse" in which:
        make_inverse(res, ASSETS / "fig_inverse.png")
    if "conditioning" in which:
        make_conditioning(res, ASSETS / "fig_conditioning.png")
    if "card" in which:
        make_card(model, ASSETS / "card_learned_amg.gif")
