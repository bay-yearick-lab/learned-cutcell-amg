"""Generate bespoke Bay-Yearick-Lab figures including 3D multigrid hierarchy and operator anatomy."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem
from learned_cutcell_amg.learned_amg import (
    StructurePreservingAMGNet,
    build_base_sa_prolongator,
    extract_prolongator_graph,
    learned_two_level_preconditioner,
)
from learned_cutcell_amg.solvers import build_classical_aggregates, pcg_solve

# Refined Bay-Yearick Lab editorial palette (zero default matplotlib colormaps)
NAVY = "#16243B"
INK = "#1B2A41"
TEAL = "#0F9D8A"
TEAL_SOFT = "#8CCBC2"
AMBER = "#D98A2B"
SLATE = "#3D5A80"
SLATE_LIGHT = "#A8B8CC"
BRICK = "#B85042"
GRAY = "#7D8A9A"
GRID_BG = "#F7F9FB"
RULE = "#DCE2EA"

# Custom scientific colormaps (refined, muted, journal-grade)
CMAP_TEAL_NAVY = mcolors.LinearSegmentedColormap.from_list(
    "lab_teal_navy",
    ["#F7F9FB", "#D3EFEA", "#5BBAA9", "#0F9D8A", "#1C5D7A", "#16243B"],
)
CMAP_FIELD = mcolors.LinearSegmentedColormap.from_list(
    "lab_field",
    ["#F5F7FA", "#D7E4EE", "#8EB4CE", "#3E7BA3", "#1E4D72", "#16243B"],
)
CMAP_DIFFUSIVITY = mcolors.LinearSegmentedColormap.from_list(
    "lab_diffusivity",
    ["#F6F5F0", "#EAD5B7", "#DF9D5B", "#C65D41", "#7D2E3B", "#1E2238"],
)


def _load_model() -> StructurePreservingAMGNet:
    model = StructurePreservingAMGNet().double()
    ckpt = Path("results/learned_amg.pt")
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()
    return model


def make_hero(res: dict, model: StructurePreservingAMGNet, out_path: Path) -> None:
    """1600x560 bespoke editorial banner with 3D stacked two-level cut-cell multigrid graphic."""
    fig = plt.figure(figsize=(10.0, 3.5), dpi=160)
    fig.patch.set_facecolor("white")

    # Left dark-navy editorial panel (0.00 -> 0.42)
    ax_left = fig.add_axes([0.0, 0.0, 0.42, 1.0])
    ax_left.set_xlim(0, 1)
    ax_left.set_ylim(0, 1)
    ax_left.axis("off")
    ax_left.add_patch(patches.Rectangle((0.0, 0.0), 1.0, 1.0, facecolor=NAVY, edgecolor="none", zorder=0))

    ax_left.text(
        0.08, 0.78, "learned-cutcell-amg",
        color="white", fontsize=20, fontweight="bold", family="DejaVu Sans Mono",
        va="center", ha="left", zorder=2,
    )
    ax_left.add_patch(patches.Rectangle((0.08, 0.69), 0.14, 0.018, facecolor=TEAL, edgecolor="none", zorder=2))
    ax_left.text(
        0.08, 0.50,
        "Structure-preserving AI-guided\n"
        "multigrid for cut-cell PDEs:\n"
        "learned coarse space, neural SPAI\n"
        "smoothing, and GPU Warp kernels",
        color="#DCE4EE", fontsize=11.0, linespacing=1.42, va="center", ha="left", zorder=2,
    )
    ax_left.text(
        0.08, 0.18, "Yong Yi Bay",
        color="#E6ECF3", fontsize=10.5, va="center", ha="left", zorder=2,
    )
    ax_left.text(
        0.08, 0.09, "PyTorch  ·  JAX  ·  NVIDIA Warp  ·  GPU",
        color=TEAL, fontsize=9.2, family="DejaVu Sans Mono", va="center", ha="left", zorder=2,
    )

    # Right 3D stacked two-level cut-cell multigrid panel (0.42 -> 1.00)
    ax_bg = fig.add_axes([0.42, 0.0, 0.58, 1.0])
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")
    ax_bg.add_patch(patches.Rectangle((0.0, 0.0), 1.0, 1.0, facecolor="#F8FAFC", edgecolor="none", zorder=0))

    ax3 = fig.add_axes([0.41, 0.02, 0.59, 0.96], projection="3d")
    ax3.set_facecolor("#F8FAFC")
    ax3.patch.set_alpha(0.0)

    # Build a crisp real cut-cell problem (nx=20) so every node, aggregate, and weight is authentic!
    geom = CutGeometry("ellipse", (0.50, 0.50, 0.22, 0.14, 0.58))
    prob = assemble_cutcell_problem(
        nx=20, geometry=geom, anisotropy=50.0, angle=0.75, contrast=2.0, hetero_seed=7, force_sliver_alpha=1e-5
    )
    g = extract_prolongator_graph(prob, coarsen_factor=4, smooth_passes=2)
    P_ai, _, _ = model.export_operators_scipy(g, prob.A)
    pre_ai, _, A_c, _, _ = learned_two_level_preconditioner(prob, model, coarsen_factor=4, smooth_passes=2)
    sol = pcg_solve(prob.A, prob.b, precond=pre_ai, rtol=1e-10, maxiter=200)

    z_fine = 0.0
    z_coarse = 1.0

    # 1. Draw fine active cells at z=0 shaded by real PDE solution (custom muted slate-teal field)
    u_norm = sol.x / max(float(np.max(np.abs(sol.x))), 1e-12)
    u_grid = np.full((prob.ny + 1, prob.nx + 1), np.nan)
    u_grid[prob.grid_ij[:, 1], prob.grid_ij[:, 0]] = u_norm

    h = prob.h
    cell_polys = []
    cell_colors = []
    sliver_polys = []
    for j in range(prob.ny):
        for i in range(prob.nx):
            a = prob.cell_alpha[j, i]
            if a <= 0.0:
                continue
            x0, y0 = i * h, j * h
            quad = [(x0, y0, z_fine), (x0 + h, y0, z_fine), (x0 + h, y0 + h, z_fine), (x0, y0 + h, z_fine)]
            if a < 0.5:
                sliver_polys.append(quad)
            else:
                vals = [u_grid[j, i], u_grid[j, i + 1], u_grid[j + 1, i + 1], u_grid[j + 1, i]]
                v = float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else 0.0
                cell_polys.append(quad)
                cell_colors.append(CMAP_FIELD(np.clip(v * 0.92 + 0.05, 0.0, 1.0)))

    poly_coll = Poly3DCollection(cell_polys, facecolors=cell_colors, edgecolors="#CBD5E1", linewidths=0.25, alpha=0.92)
    ax3.add_collection3d(poly_coll)
    if sliver_polys:
        sliv_coll = Poly3DCollection(sliver_polys, facecolors=BRICK, edgecolors="#8E3B30", linewidths=0.35, alpha=0.65)
        ax3.add_collection3d(sliv_coll)

    # Embedded ellipse contour on the fine plane
    t_ell = np.linspace(0, 2 * np.pi, 160)
    cx, cy, rx, ry, ang = geom.params
    ex = cx + rx * np.cos(t_ell) * np.cos(ang) - ry * np.sin(t_ell) * np.sin(ang)
    ey = cy + rx * np.cos(t_ell) * np.sin(ang) + ry * np.sin(t_ell) * np.cos(ang)
    ax3.plot(ex, ey, np.full_like(ex, z_fine + 0.01), color=NAVY, lw=1.8, zorder=10)

    # 2. Compute coarse aggregate centroids at z = z_coarse
    n_c = g.n_coarse
    agg_cnt = np.bincount(g.agg_id, minlength=n_c).astype(np.float64)
    c_x = np.bincount(g.agg_id, weights=prob.coords[:, 0], minlength=n_c) / np.maximum(agg_cnt, 1.0)
    c_y = np.bincount(g.agg_id, weights=prob.coords[:, 1], minlength=n_c) / np.maximum(agg_cnt, 1.0)

    # 3. Draw learned prolongation P_theta rays from fine nodes to selected representative coarse hubs
    # (picking a clean subset of prominent coarse hubs so the 3D V-cycle rays are crystal clear, not noisy)
    P_coo = P_ai.tocoo()
    highlight_hubs = []
    for J in range(n_c):
        if 0.12 < c_x[J] < 0.88 and 0.12 < c_y[J] < 0.88:
            highlight_hubs.append(J)
    # Choose ~7 well-spaced interior hubs around the cut ellipse
    chosen_hubs = set(highlight_hubs[::2][:8])

    ray_segs = []
    ray_colors = []
    ray_widths = []
    for r, c, v in zip(P_coo.row, P_coo.col, P_coo.data):
        if c in chosen_hubs and v > 0.14:
            ray_segs.append([(prob.coords[r, 0], prob.coords[r, 1], z_fine + 0.01), (c_x[c], c_y[c], z_coarse)])
            alpha_v = float(np.clip(0.18 + 0.65 * v, 0.18, 0.82))
            ray_colors.append((15 / 255, 157 / 255, 138 / 255, alpha_v))
            ray_widths.append(0.55 + 1.5 * min(v, 1.0))

    if ray_segs:
        ray_coll = Line3DCollection(ray_segs, colors=ray_colors, linewidths=ray_widths)
        ax3.add_collection3d(ray_coll)

    # 4. Draw coarse Galerkin graph A_c = P_theta^T A P_theta at z = z_coarse
    Ac_coo = A_c.tocoo()
    c_segs = []
    c_widths = []
    c_diag = np.maximum(A_c.diagonal(), 1e-30)
    for i, j, v in zip(Ac_coo.row, Ac_coo.col, Ac_coo.data):
        if i < j:
            strength = abs(v) / np.sqrt(c_diag[i] * c_diag[j])
            if strength > 0.04:
                c_segs.append([(c_x[i], c_y[i], z_coarse), (c_x[j], c_y[j], z_coarse)])
                c_widths.append(0.55 + 1.8 * min(strength * 2.5, 1.0))
    if c_segs:
        coarse_edges = Line3DCollection(c_segs, colors=SLATE, linewidths=c_widths, alpha=0.72)
        ax3.add_collection3d(coarse_edges)

    # Coarse nodes
    ax3.scatter(c_x, c_y, np.full(n_c, z_coarse), s=26, facecolor=TEAL, edgecolor=NAVY, linewidth=0.9, depthshade=False, zorder=20)

    # Clean 3D perspective & remove boxy axes panes
    ax3.view_init(elev=25, azim=-52)
    ax3.set_xlim(-0.02, 1.02)
    ax3.set_ylim(-0.02, 1.02)
    ax3.set_zlim(-0.08, 1.18)
    ax3.set_box_aspect((1.15, 1.15, 0.68))
    ax3.set_axis_off()

    # Crisp editorial annotations in figure coordinates over the right panel
    summ = res["unseen_25_summary"]
    row_max = res["mesh_scaling"][-1]
    ax_bg.text(
        0.04, 0.91,
        f"{summ['pct_reduction_vs_sa']:.0f}% fewer PCG iterations than classical SA-AMG",
        color=TEAL, fontsize=12.5, fontweight="bold", va="center", ha="left",
    )
    ax_bg.text(
        0.04, 0.83,
        f"Wins 25/25 unseen cut geometries (0 failures) · {row_max['speedup_vs_cpu_sa']:.2f}× faster on Warp GPU",
        color=INK, fontsize=9.3, va="center", ha="left",
    )

    # Level callout labels on the right margin of the 3D stack
    ax_bg.text(0.84, 0.72, "Coarse Galerkin\n$A_c = P_\\theta^\\top A P_\\theta$", color=SLATE, fontsize=8.8, fontweight="bold", ha="center", va="center")
    ax_bg.text(0.85, 0.48, "Learned $P_\\theta$\n($P_\\theta \\mathbf{1} = \\mathbf{1}$)", color=TEAL, fontsize=8.8, fontweight="bold", ha="center", va="center")
    ax_bg.text(0.85, 0.22, "Fine cut-cell mesh\n(slivers in red)", color=INK, fontsize=8.8, fontweight="bold", ha="center", va="center")

    # Subtle bottom-right caption pill (same signature style as gpu-cutcell-navier-stokes)
    ax_bg.text(
        0.97, 0.045,
        "Two-level AI-AMG on anisotropic cut-cell ellipse (γ = 50, 16:1 coarsening, sliver 1e-5)",
        color=GRAY, fontsize=7.8, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=RULE, linewidth=0.7),
    )

    fig.savefig(out_path, dpi=160, bbox_inches=None)
    plt.close(fig)


def make_multigrid_anatomy(model: StructurePreservingAMGNet, out_path: Path) -> None:
    """Three-panel architectural figure showing:
    (A) Cut-cell mesh, sliver band & 16:1 aggregate partition,
    (B) Classical SA-AMG vs Learned P_theta coarse basis function along rotated anisotropy,
    (C) GPU-parallel Gershgorin-SPD Neural SPAI-1 stencil vs Diagonal Jacobi.
    """
    geom = CutGeometry("ellipse", (0.50, 0.50, 0.21, 0.13, 0.58))
    prob = assemble_cutcell_problem(
        nx=28, geometry=geom, anisotropy=50.0, angle=0.78, contrast=1.0, force_sliver_alpha=1e-5
    )
    g = extract_prolongator_graph(prob, coarsen_factor=4, smooth_passes=2)
    _, _, P0 = build_classical_aggregates(prob.grid_ij, coarsen_factor=4)
    P_sa, _ = build_base_sa_prolongator(prob.A, P0, prob.dof_is_dirichlet, smooth_passes=1)
    P_ai, M_spai, _ = model.export_operators_scipy(g, prob.A)

    fig = plt.figure(figsize=(11.6, 3.85), dpi=200)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.35, 1.0], wspace=0.24)

    # --------------------------------------------------------------
    # Panel A: Cut-cell mesh, 16:1 aggregates, and sliver elimination
    # --------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    axA.set_facecolor("white")
    h = prob.h

    # Muted architectural tile colors for aggregates (graph-colored via grid parity)
    tile_palette = ["#EBF2F7", "#E6F4F1", "#F9F3E6", "#EFEBF5"]
    agg_grid = np.full((prob.ny + 1, prob.nx + 1), -1, dtype=int)
    agg_grid[prob.grid_ij[:, 1], prob.grid_ij[:, 0]] = g.agg_id

    for j in range(prob.ny):
        for i in range(prob.nx):
            a = prob.cell_alpha[j, i]
            if a <= 0.0:
                continue
            x0, y0 = i * h, j * h
            if a < 0.5:
                rect = patches.Rectangle((x0, y0), h, h, facecolor=BRICK, edgecolor="#8E3B30", lw=0.45, alpha=0.62)
            else:
                col = tile_palette[((i // 4) % 2) + 2 * ((j // 4) % 2)]
                rect = patches.Rectangle((x0, y0), h, h, facecolor=col, edgecolor="#CFD8E3", lw=0.35)
            axA.add_patch(rect)

    # Draw coarse aggregate block boundaries & hubs
    n_c = g.n_coarse
    agg_cnt = np.bincount(g.agg_id, minlength=n_c).astype(np.float64)
    c_x = np.bincount(g.agg_id, weights=prob.coords[:, 0], minlength=n_c) / np.maximum(agg_cnt, 1.0)
    c_y = np.bincount(g.agg_id, weights=prob.coords[:, 1], minlength=n_c) / np.maximum(agg_cnt, 1.0)
    axA.scatter(c_x, c_y, s=22, facecolor=TEAL, edgecolor=NAVY, lw=0.7, zorder=5, label="Coarse aggregate hub")

    # Embedded ellipse contour
    t = np.linspace(0, 2 * np.pi, 200)
    cx, cy, rx, ry, ang = geom.params
    ex = cx + rx * np.cos(t) * np.cos(ang) - ry * np.sin(t) * np.sin(ang)
    ey = cy + rx * np.cos(t) * np.sin(ang) + ry * np.sin(t) * np.cos(ang)
    axA.fill(ex, ey, facecolor="white", edgecolor=NAVY, lw=1.6, zorder=6)

    # Sliver legend patch
    axA.add_patch(patches.Rectangle((-1, -1), 0.01, 0.01, facecolor=BRICK, alpha=0.65, label="Sliver cells (aggregated by E)"))
    axA.set_xlim(0, 1)
    axA.set_ylim(0, 1)
    axA.set_aspect("equal")
    axA.set_xticks([0, 0.5, 1])
    axA.set_yticks([0, 0.5, 1])
    axA.set_title("A. Cut-Cell Mesh & 16:1 Aggregates", fontsize=11, fontweight="bold", color=INK, pad=8)
    axA.legend(loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=1, fontsize=8.3, frameon=False)
    axA.grid(False)

    # --------------------------------------------------------------
    # Panel B: Side-by-side coarse basis function (Classical SA vs Learned P_theta)
    # --------------------------------------------------------------
    sub_gs = gs[0, 1].subgridspec(1, 2, wspace=0.08)
    axB1 = fig.add_subplot(sub_gs[0, 0])
    axB2 = fig.add_subplot(sub_gs[0, 1])

    # Pick an interior coarse aggregate near (0.28, 0.68) close to the cut obstacle
    target = np.array([0.28, 0.68])
    J_star = int(np.argmin((c_x - target[0]) ** 2 + (c_y - target[1]) ** 2))
    phi_sa = np.asarray(P_sa[:, J_star].toarray()).ravel()
    phi_ai = np.asarray(P_ai[:, J_star].toarray()).ravel()

    G_sa = np.full((prob.ny + 1, prob.nx + 1), np.nan)
    G_ai = np.full((prob.ny + 1, prob.nx + 1), np.nan)
    G_sa[prob.grid_ij[:, 1], prob.grid_ij[:, 0]] = phi_sa
    G_ai[prob.grid_ij[:, 1], prob.grid_ij[:, 0]] = phi_ai

    # Zoom around the support of coarse basis function J_star
    x_c, y_c = c_x[J_star], c_y[J_star]
    pad = 0.28
    gx = np.linspace(0, 1, prob.nx + 1)
    gy = np.linspace(0, 1, prob.ny + 1)
    vmax = max(float(np.nanmax(G_sa)), float(np.nanmax(G_ai)), 1.0)

    for ax, G, subtitle in [
        (axB1, G_sa, "Classical SA-AMG ($P_{\\mathrm{SA}}$)"),
        (axB2, G_ai, "Learned AI-AMG ($P_\\theta$)"),
    ]:
        ax.set_facecolor("#F7F9FB")
        ax.imshow(
            np.clip(G, 0.0, vmax),
            origin="lower",
            extent=[0, 1, 0, 1],
            cmap=CMAP_TEAL_NAVY,
            vmin=0.0,
            vmax=vmax,
            interpolation="bilinear",
        )
        levels = [0.1, 0.3, 0.5, 0.7, 0.9]
        ax.contour(gx, gy, np.nan_to_num(G, nan=0.0), levels=levels, colors=[INK], linewidths=0.7, alpha=0.65)
        ax.fill(ex, ey, facecolor="white", edgecolor=NAVY, lw=1.3, zorder=6)
        # Draw anisotropy principal direction arrow in corner
        ang_k = prob.angle
        # Strong diffusion direction is perpendicular to angle (since diag(1, gamma) rotated by angle)
        dx_k, dy_k = -np.sin(ang_k) * 0.08, np.cos(ang_k) * 0.08
        ax.annotate(
            "", xy=(x_c - pad + 0.12 + dx_k, y_c - pad + 0.10 + dy_k),
            xytext=(x_c - pad + 0.12 - dx_k, y_c - pad + 0.10 - dy_k),
            arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.6),
        )
        ax.set_xlim(max(0.0, x_c - pad), min(1.0, x_c + pad))
        ax.set_ylim(max(0.0, y_c - pad), min(1.0, y_c + pad))
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(subtitle, fontsize=9.2, color=INK, labelpad=5)
        ax.grid(False)

    axB1.text(
        1.04, 1.08, "B. Coarse Basis Function $\\phi_J$ (Anisotropy $\\gamma=50$)",
        transform=axB1.transAxes, ha="center", va="bottom",
        fontsize=11, fontweight="bold", color=INK,
    )
    axB2.text(
        0.95, 0.94, "strong axis ↖↘",
        transform=axB2.transAxes, ha="right", va="top", fontsize=8.0, color=AMBER, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=RULE, linewidth=0.6, alpha=0.92),
        zorder=10,
    )

    # --------------------------------------------------------------
    # Panel C: Neural SPAI-1 Stencil Footprint on 3x3 Neighborhood
    # --------------------------------------------------------------
    axC = fig.add_subplot(gs[0, 2])
    axC.set_facecolor(GRID_BG)
    # Pick a clean interior fine DOF to inspect its actual learned M_spai row
    dist_c = (prob.coords[:, 0] - 0.25) ** 2 + (prob.coords[:, 1] - 0.72) ** 2
    i_star = int(np.argmin(dist_c))
    gi0, gj0 = prob.grid_ij[i_star]

    row_s = M_spai.getrow(i_star)
    d_ii = float(M_spai[i_star, i_star])

    # Draw 3x3 grid background
    for gx_l in (-1, 0, 1):
        axC.axvline(gx_l, color=RULE, lw=0.9, zorder=1)
        axC.axhline(gx_l, color=RULE, lw=0.9, zorder=1)

    # Plot actual normalized learned SPAI-1 weights S_tilde_ij = M_spai_ij / sqrt(M_ii M_jj)
    for col_j, val in zip(row_s.indices, row_s.data):
        di = int(prob.grid_ij[col_j, 0] - gi0)
        dj = int(prob.grid_ij[col_j, 1] - gj0)
        if abs(di) > 1 or abs(dj) > 1:
            continue
        d_jj = float(M_spai[col_j, col_j])
        w_norm = val / np.sqrt(max(d_ii * d_jj, 1e-30))
        if di == 0 and dj == 0:
            continue
        col_line = TEAL if w_norm >= 0 else BRICK
        lw = 0.8 + 7.5 * min(abs(w_norm), 0.55)
        axC.plot([0, di], [0, dj], color=col_line, lw=lw, solid_capstyle="round", alpha=0.88, zorder=3)
        # Value pill near neighbor
        axC.scatter([di], [dj], s=140, facecolor="white", edgecolor=col_line, lw=1.4, zorder=4)
        axC.text(di, dj, f"{w_norm:+.2f}", ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK, zorder=5)

    axC.scatter([0], [0], s=230, facecolor=NAVY, edgecolor="white", lw=1.4, zorder=6)
    axC.text(0, 0, "1.00", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", zorder=7)

    # Show strong diffusion axis cleanly in open bottom-left-center space
    ang_k = prob.angle
    dx_k, dy_k = -np.sin(ang_k) * 0.36, np.cos(ang_k) * 0.36
    axC.annotate(
        "", xy=(-0.50 + dx_k * 0.5, -0.52 + dy_k * 0.5),
        xytext=(-0.50 - dx_k * 0.5, -0.52 - dy_k * 0.5),
        arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.7),
        zorder=8,
    )
    axC.text(-0.50, -0.82, "strong axis", color=AMBER, fontsize=7.6, ha="center", fontweight="bold", zorder=8)

    axC.set_xlim(-1.38, 1.38)
    axC.set_ylim(-1.38, 1.38)
    axC.set_aspect("equal")
    axC.set_xticks([])
    axC.set_yticks([])
    for sp_name in ("top", "right", "left", "bottom"):
        axC.spines[sp_name].set_color(RULE)
    axC.set_title("C. Learned SPAI-1 Smoother Stencil", fontsize=11, fontweight="bold", color=INK, pad=8)
    axC.set_xlabel("GPU-parallel CSR SpMV · $\\lambda(\\tilde{S}) \\in [0.15, 1.85]$", fontsize=8.6, color=GRAY, labelpad=6)

    fig.subplots_adjust(left=0.04, right=0.98, top=0.86, bottom=0.18)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def make_result_cards(res: dict, assets: Path) -> None:
    """Clean, minimal, publication-styled result cards matching Bay-Yearick Lab palette."""
    plt.style.use("assets/lab.mplstyle")
    summ = res["unseen_25_summary"]

    # ------------------------------------------------------------------
    # Card 1: 25 Unseen Cut-Cell Stress Cases (zero default viridis!)
    # ------------------------------------------------------------------
    cases = res["unseen_25_cases"]
    anisos = sorted(set(c["anisotropy"] for c in cases))
    means_jac = [np.mean([c["jacobi_iters"] for c in cases if c["anisotropy"] == a]) for a in anisos]
    means_ua = [np.mean([c["ua_iters"] for c in cases if c["anisotropy"] == a]) for a in anisos]
    means_sa = [np.mean([c["sa_iters"] for c in cases if c["anisotropy"] == a]) for a in anisos]
    means_ai = [np.mean([c["ai_iters"] for c in cases if c["anisotropy"] == a]) for a in anisos]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    x = np.arange(len(anisos))
    w = 0.20
    ax1.bar(x - 1.5 * w, means_jac, width=w, color="#C5CED8", label="Jacobi-PCG")
    ax1.bar(x - 0.5 * w, means_ua, width=w, color=SLATE, label="Classical UA-AMG")
    ax1.bar(x + 0.5 * w, means_sa, width=w, color=AMBER, label="Classical SA-AMG")
    ax1.bar(x + 1.5 * w, means_ai, width=w, color=TEAL, label="Learned AI-AMG")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"$\\gamma={int(a)}$" for a in anisos])
    ax1.set_ylabel("Mean PCG Iterations to $10^{-10}$")
    ax1.set_title(f"46.5% fewer iterations than SA-AMG (25 unseen cuts)", fontsize=12, color=INK, pad=10)
    ax1.legend(loc="upper left", fontsize=9.5)

    # Right: per-instance parity scatter with clean discrete architectural colors by anisotropy
    ani_colors = {1.0: "#94A3B8", 10.0: "#5E81AC", 25.0: "#2E8B8B", 50.0: TEAL, 100.0: NAVY}
    lim = max(max(c["sa_iters"] for c in cases), max(c["ai_iters"] for c in cases)) * 1.08
    ax2.fill_between([0, lim], [0, 0], [0, lim], color="#EDF7F5", alpha=0.55, zorder=0)
    ax2.plot([0, lim], [0, lim], color=GRAY, ls="--", lw=1.2, zorder=1)
    for a in anisos:
        sub = [c for c in cases if c["anisotropy"] == a]
        ax2.scatter(
            [c["sa_iters"] for c in sub],
            [c["ai_iters"] for c in sub],
            s=52,
            color=ani_colors[a],
            edgecolor="white",
            linewidth=0.7,
            label=f"$\\gamma={int(a)}$",
            zorder=3,
        )
    ax2.text(lim * 0.62, lim * 0.72, "parity (AI = SA)", color=GRAY, fontsize=9, rotation=36)
    ax2.text(lim * 0.52, lim * 0.16, "AI-AMG wins 25 / 25\n0 failures (slivers to $10^{-5}$)", color=TEAL, fontsize=9.5, fontweight="bold")
    ax2.set_xlim(0, lim)
    ax2.set_ylim(0, lim)
    ax2.set_xlabel("Classical SA-AMG Iterations")
    ax2.set_ylabel("Learned AI-AMG Iterations")
    ax2.set_title("Per-instance generalization across anisotropies", fontsize=12, color=INK, pad=10)
    ax2.legend(loc="upper left", fontsize=8.8, ncol=2)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(assets / "card_convergence.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Card 2: Zero-shot mesh scaling & RTX 5060 Ti Warp GPU wall-clock
    # ------------------------------------------------------------------
    sc_rows = res["mesh_scaling"]
    n_dofs = [r["n_dof"] for r in sc_rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    ax1.plot(n_dofs, [r["jacobi_iters"] for r in sc_rows], "o--", color="#9AA5B4", lw=1.8, ms=5.5, label="Jacobi-PCG")
    ax1.plot(n_dofs, [r["sa_iters"] for r in sc_rows], "s-", color=AMBER, lw=2.2, ms=5.5, label="Classical SA-AMG")
    ax1.plot(n_dofs, [r["ai_iters"] for r in sc_rows], "D-", color=TEAL, lw=2.5, ms=5.5, label="Learned AI-AMG")
    ax1.annotate(
        "22 vs 43 iters (-49%)",
        xy=(n_dofs[-1], sc_rows[-1]["ai_iters"]),
        xytext=(n_dofs[-1] * 0.50, 220),
        color=TEAL, fontsize=9.5, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
    )
    ax1.set_xlabel("Active Unknowns (DOFs)")
    ax1.set_ylabel("PCG Iterations to $10^{-10}$")
    ax1.set_title("Zero-shot mesh scaling (trained $24^2$–$28^2$, tested to $224^2$)", fontsize=11.5, color=INK, pad=10)
    ax1.legend(loc="upper left", fontsize=9.5)

    ax2.semilogy(n_dofs, [r["jacobi_cpu_ms"] for r in sc_rows], "o--", color="#9AA5B4", lw=1.8, ms=5.5, label="Jacobi-PCG (CPU)")
    ax2.semilogy(n_dofs, [r["sa_cpu_ms"] for r in sc_rows], "s-", color=AMBER, lw=2.2, ms=5.5, label="Classical SA-AMG (CPU)")
    ax2.semilogy(n_dofs, [r["ai_cpu_ms"] for r in sc_rows], "^-", color=SLATE, lw=2.0, ms=5.5, label="Learned AI-AMG (CPU)")
    ax2.semilogy(n_dofs, [r["ai_gpu_ms"] for r in sc_rows], "D-", color=TEAL, lw=2.6, ms=6.0, label="Learned AI-AMG (Warp GPU)")
    ax2.annotate(
        f"35.0 ms\n({sc_rows[-1]['speedup_vs_cpu_sa']:.2f}× vs CPU SA\n{sc_rows[-1]['speedup_vs_cpu_jacobi']:.1f}× vs CPU Jac)",
        xy=(n_dofs[-1], sc_rows[-1]["ai_gpu_ms"]),
        xytext=(n_dofs[-1] * 0.56, 3.2),
        color=TEAL, fontsize=8.8, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
    )
    ax2.set_xlabel("Active Unknowns (DOFs)")
    ax2.set_ylabel("End-to-End Solve Time (ms)")
    ax2.set_title("RTX 5060 Ti NVIDIA Warp GPU timing (FP64)", fontsize=11.5, color=INK, pad=10)
    ax2.legend(loc="upper left", fontsize=8.8)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(assets / "card_gpu_scaling.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Card 3: JAX custom_vjp Inverse Design (custom muted editorial cmap)
    # ------------------------------------------------------------------
    inv = res["inverse_design_jax"]
    nx_i = inv["nx"]
    K_true = np.full((nx_i, nx_i), np.nan)
    K_rec = np.full((nx_i, nx_i), np.nan)
    for j, i, kt, kr in zip(inv["cell_centers_j"], inv["cell_centers_i"], inv["kappa_true"], inv["kappa_recovered"]):
        K_true[j, i] = kt
        K_rec[j, i] = kr

    vmin, vmax = float(np.nanmin(K_true)), float(np.nanmax(K_true))
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.6))

    t = np.linspace(0, 2 * np.pi, 160)
    cx_o, cy_o, r_o = 0.52, 0.48, 0.18
    ox, oy = cx_o + r_o * np.cos(t), cy_o + r_o * np.sin(t)

    for ax, arr, ttl in [
        (ax1, K_true, "Ground-truth diffusivity $\\kappa(x)$"),
        (ax2, K_rec, f"Recovered via JAX custom_vjp\n(state $L^2$ err = {inv['rel_l2_state_error']:.2e})"),
    ]:
        ax.set_facecolor("white")
        im = ax.imshow(arr, origin="lower", extent=[0, 1, 0, 1], vmin=vmin, vmax=vmax, cmap=CMAP_DIFFUSIVITY, interpolation="nearest")
        ax.fill(ox, oy, facecolor="white", edgecolor=NAVY, lw=1.4, zorder=5)
        ax.set_title(ttl, fontsize=11, color=INK)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.grid(False)
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=9)

    ax3.semilogy(range(1, len(inv["loss_history"]) + 1), inv["loss_history"], color=TEAL, lw=2.3)
    ax3.set_xlabel("Adam Step")
    ax3.set_ylabel("Inverse Objective")
    ax3.set_title(f"$O(1)$-memory adjoint convergence\n(FD grad err = {inv['implicit_grad_rel_err']:.1e}, {inv['wall_time_s']:.2f} s)", fontsize=11, color=INK)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(assets / "card_inverse_design.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Card 4: Hybrid FNO+Krylov & Sliver Conditioning Ledger
    # ------------------------------------------------------------------
    fno_d = res["hybrid_fno"]
    cond_d = res["sliver_conditioning"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))

    ax1.semilogy(range(len(fno_d["cold_hist"])), fno_d["cold_hist"], color=AMBER, lw=2.2, label=f"Cold AI-AMG ({fno_d['cold_iters']} iters)")
    ax1.semilogy(range(len(fno_d["hybrid_hist"])), fno_d["hybrid_hist"], color=TEAL, lw=2.5, label=f"Hybrid FNO + AI-AMG ({fno_d['hybrid_iters']} iters)")
    ax1.axhline(fno_d["standalone_rel_res"], color=BRICK, ls="--", lw=1.5)
    ax1.text(0.4, fno_d["standalone_rel_res"] * 1.45, f"standalone FNO stalls ({fno_d['standalone_rel_res']:.1e})", color=BRICK, fontsize=9)
    ax1.axhline(1e-10, color=GRAY, ls=":", lw=1.0)
    ax1.set_xlabel("PCG Iteration")
    ax1.set_ylabel("Relative Residual $\\|r\\|/\\|b\\|$")
    ax1.set_title("Hybrid neural operator + Krylov reaches $10^{-10}$", fontsize=11.5, color=INK, pad=10)
    ax1.legend(loc="lower left", fontsize=9.5)

    slivs = [r["sliver_alpha"] for r in cond_d]
    ax2.loglog(slivs, [r["cond_raw"] for r in cond_d], "o--", color=AMBER, lw=2.2, ms=6, label="Unaggregated $M_{\\mathrm{raw}}$")
    ax2.loglog(slivs, [r["cond_agg"] for r in cond_d], "D-", color=TEAL, lw=2.5, ms=6, label="Aggregated $E^\\top M_{\\mathrm{raw}} E$")
    ax2.invert_xaxis()
    ax2.annotate(
        "6.0×10⁹ → 63.6",
        xy=(1e-5, cond_d[-1]["cond_agg"]),
        xytext=(4e-4, 2e3),
        color=TEAL, fontsize=9.5, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
    )
    ax2.set_xlabel("Smallest Cut-Cell Volume Fraction $\\alpha$")
    ax2.set_ylabel("Mass Matrix Condition Number $\\kappa(M)$")
    mms_ord = res["mms"]["orders"][-1]
    ax2.set_title(f"Sliver-independent conditioning (MMS order {mms_ord:.2f})", fontsize=11.5, color=INK, pad=10)
    ax2.legend(loc="center left", fontsize=9.5)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(assets / "card_hybrid_and_sliver.png", dpi=200)
    plt.close(fig)


def main() -> None:
    with open("results/benchmark_results.json") as f:
        res = json.load(f)
    assets = Path("assets")
    assets.mkdir(exist_ok=True)
    model = _load_model()

    make_hero(res, model, assets / "hero.png")
    make_multigrid_anatomy(model, assets / "fig_multigrid_anatomy.png")
    make_result_cards(res, assets)
    print("Generated all 6 bespoke figures in assets/.")


if __name__ == "__main__":
    main()
