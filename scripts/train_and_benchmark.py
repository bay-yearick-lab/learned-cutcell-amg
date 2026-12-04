"""Full RTX 5060 Ti training and 6-metric NVIDIA evaluation benchmark suite.

Evaluates:
1. Convergence rate & failure rate across 25 unseen anisotropic cut-cell geometries (slivers down to 1e-5)
2. Zero-shot mesh-size scaling (32^2 -> 128^2) & NVIDIA Warp GPU wall-clock speedup + memory footprint
3. Hybrid FNO neural-operator warm-start + learned-AMG PCG refinement vs standalone FNO
4. JAX custom_vjp + PyTorch implicit differentiation for PDE-constrained inverse diffusivity design
5. MMS second-order correctness & discrete flux conservation ledger (to ~1e-15)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem
from learned_cutcell_amg.hybrid_control import (
    OnlineSolverController,
    predict_fno_warmstart,
    train_fno_warmstarter,
)
from learned_cutcell_amg.implicit_diff import run_jax_inverse_design
from learned_cutcell_amg.learned_amg import (
    build_base_sa_prolongator,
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
from learned_cutcell_amg.warp_kernels import (
    WarpCSRMatrix,
    WarpTwoLevelPreconditioner,
    ensure_warp_init,
    warp_gpu_pcg_solve,
)


def main() -> None:
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ensure_warp_init()
    wdev = "cuda:0" if wp.is_cuda_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== Running full benchmark on {gpu_name} (Warp={wdev}) ===")

    # ------------------------------------------------------------------
    # 1. Solver-in-the-loop GPU training on small meshes (nx = 24..28)
    # ------------------------------------------------------------------
    coarsen_factor = 4
    smooth_passes = 2
    train_specs = [
        (24, CutGeometry("circle", (0.50, 0.50, 0.19)), 1.0, 0.00, 1.0, 0, None),
        (24, CutGeometry("circle", (0.50, 0.50, 0.19)), 10.0, 0.20, 2.0, 1, None),
        (24, CutGeometry("circle", (0.45, 0.55, 0.18)), 30.0, 0.65, 4.0, 2, 1e-5),
        (24, CutGeometry("oblique", (0.35, 0.18)), 50.0, 1.05, 3.0, 3, 1e-5),
        (24, CutGeometry("oblique", (1.10, 0.16)), 80.0, 0.40, 5.0, 4, None),
        (24, CutGeometry("wavy", (0.80, 0.07, 2.0, 0.2)), 25.0, 1.35, 3.0, 5, None),
        (24, CutGeometry("wavy", (0.76, 0.09, 1.5, 1.1)), 60.0, 0.80, 6.0, 6, 1e-5),
        (28, CutGeometry("circle", (0.54, 0.46, 0.20)), 100.0, 0.30, 4.0, 7, 1e-5),
        (28, CutGeometry("oblique", (-0.55, 0.15)), 40.0, 1.25, 2.0, 8, None),
        (24, CutGeometry("full"), 50.0, 0.50, 5.0, 9, None),
        (28, CutGeometry("circle", (0.48, 0.52, 0.17)), 15.0, 1.50, 8.0, 10, None),
    ]
    train_probs = [
        assemble_cutcell_problem(
            nx=nx,
            geometry=geom,
            anisotropy=ani,
            angle=ang,
            contrast=con,
            hetero_seed=sd,
            force_sliver_alpha=sliv,
        )
        for (nx, geom, ani, ang, con, sd, sliv) in train_specs
    ]

    t_train0 = time.perf_counter()
    model, train_losses = train_learned_amg(
        train_probs,
        epochs=140,
        unroll_k=4,
        batch_vectors=16,
        lr=3e-3,
        coarsen_factor=coarsen_factor,
        smooth_passes=smooth_passes,
        device=device,
        seed=42,
        verbose=True,
    )
    train_time_s = time.perf_counter() - t_train0
    torch.save(model.state_dict(), out_dir / "learned_amg.pt")
    print(f"Training complete in {train_time_s:.2f} s; initial loss={train_losses[0]:.4f} -> final={train_losses[-1]:.4f}")

    # ------------------------------------------------------------------
    # 2. Benchmark 1: 25 unseen cut-cell geometries & sliver stress suite
    # ------------------------------------------------------------------
    rng = np.random.default_rng(2026)
    unseen_cases = []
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
            nx=48,
            geometry=geom,
            anisotropy=ani,
            angle=ang,
            contrast=con,
            hetero_seed=1000 + idx,
            force_sliver_alpha=sliv,
        )
        inv_d = np.where(prob.A.diagonal() > 1e-30, 1.0 / prob.A.diagonal(), 0.0)
        res_jac = pcg_solve(prob.A, prob.b, precond=lambda r: inv_d * r, rtol=1e-10, maxiter=800)

        _, _, P0 = build_classical_aggregates(prob.grid_ij, coarsen_factor=coarsen_factor)
        P_ua = build_classical_prolongation(prob.A, P0, method="ua")
        pre_ua, _ = two_level_amg_preconditioner(prob.A, P_ua, smoother="jacobi", nu=1)
        res_ua = pcg_solve(prob.A, prob.b, precond=pre_ua, rtol=1e-10, maxiter=500)

        # Standard 1-pass SA-AMG (Chebyshev nu=2)
        P_sa, _ = build_base_sa_prolongator(prob.A, P0, prob.dof_is_dirichlet, smooth_passes=1)
        pre_sa, _ = two_level_amg_preconditioner(prob.A, P_sa, smoother="chebyshev", nu=2)
        res_sa = pcg_solve(prob.A, prob.b, precond=pre_sa, rtol=1e-10, maxiter=500)

        # Same-sparsity 2-pass SA-AMG (Chebyshev nu=2): exact sparsity match to learned AMG
        P_sa2, _ = build_base_sa_prolongator(prob.A, P0, prob.dof_is_dirichlet, smooth_passes=smooth_passes)
        pre_sa2, _ = two_level_amg_preconditioner(prob.A, P_sa2, smoother="chebyshev", nu=2)
        res_sa2 = pcg_solve(prob.A, prob.b, precond=pre_sa2, rtol=1e-10, maxiter=500)

        pre_ai, P_ai, _, _, _ = learned_two_level_preconditioner(
            prob, model, coarsen_factor=coarsen_factor, smooth_passes=smooth_passes
        )
        res_ai = pcg_solve(prob.A, prob.b, precond=pre_ai, rtol=1e-10, maxiter=500)

        ones = np.ones(prob.A_neumann.shape[0])
        cons_res = float(
            np.linalg.norm(prob.A_neumann @ ones, ord=np.inf)
            / np.linalg.norm(prob.A_neumann.diagonal(), ord=np.inf)
        )
        pu_err = float(np.max(np.abs(np.asarray(P_ai.sum(axis=1)).ravel() - 1.0)))

        unseen_cases.append(
            {
                "id": idx,
                "geometry": geom.kind,
                "n_dof": int(prob.A.shape[0]),
                "anisotropy": ani,
                "angle": ang,
                "contrast": con,
                "sliver_alpha": float(prob.min_sliver_alpha),
                "jacobi_iters": res_jac.iterations,
                "jacobi_conv": res_jac.converged,
                "ua_iters": res_ua.iterations,
                "ua_conv": res_ua.converged,
                "sa_iters": res_sa.iterations,
                "sa_conv": res_sa.converged,
                "sa2_iters": res_sa2.iterations,
                "sa2_conv": res_sa2.converged,
                "ai_iters": res_ai.iterations,
                "ai_conv": res_ai.converged,
                "ai_rate": res_ai.asymptotic_rate,
                "sa_rate": res_sa.asymptotic_rate,
                "conservation_res": cons_res,
                "pu_err": pu_err,
            }
        )

    # Online solver controller verification across 10 mixed easy/hard cases
    ctrl = OnlineSolverController(amg_model=model, coarsen_factor=coarsen_factor)
    ctrl_failures = 0
    ctrl_escalations = 0
    ctrl_records = []
    for k in range(10):
        easy = k < 5
        prob_c = assemble_cutcell_problem(
            nx=28 if easy else 48,
            geometry=CutGeometry("circle", (0.5, 0.5, 0.18)) if easy else CutGeometry("ellipse", (0.48, 0.52, 0.21, 0.12, 0.7)),
            anisotropy=1.0 if easy else 60.0,
            angle=0.5,
            contrast=1.0 if easy else 5.0,
            hetero_seed=500 + k,
            force_sliver_alpha=None if easy else 1e-5,
        )
        dec = ctrl.solve(prob_c, rtol=1e-10, maxiter=300)
        if not dec.result.converged:
            ctrl_failures += 1
        if dec.escalated:
            ctrl_escalations += 1
        ctrl_records.append(
            {
                "easy": easy,
                "initial": dec.initial_strategy,
                "final": dec.final_strategy,
                "escalated": dec.escalated,
                "iters": dec.result.iterations,
                "converged": dec.result.converged,
            }
        )

    mean_jac = float(np.mean([c["jacobi_iters"] for c in unseen_cases]))
    mean_ua = float(np.mean([c["ua_iters"] for c in unseen_cases]))
    mean_sa = float(np.mean([c["sa_iters"] for c in unseen_cases]))
    mean_sa2 = float(np.mean([c["sa2_iters"] for c in unseen_cases]))
    mean_ai = float(np.mean([c["ai_iters"] for c in unseen_cases]))
    fail_jac = sum(not c["jacobi_conv"] for c in unseen_cases)
    fail_sa = sum(not c["sa_conv"] for c in unseen_cases)
    fail_ai = sum(not c["ai_conv"] for c in unseen_cases)
    print(f"\n25 Unseen Cut-Cell Stress Cases (nx=48, 16:1 coarsening, anisotropy 1..100, slivers 1e-1..1e-5):")
    print(f"  Jacobi-PCG         : mean {mean_jac:.1f} iters, failures={fail_jac}/25")
    print(f"  Classical UA-AMG   : mean {mean_ua:.1f} iters")
    print(f"  Classical SA-AMG   : mean {mean_sa:.1f} iters, failures={fail_sa}/25")
    print(f"  Classical 2-Pass SA: mean {mean_sa2:.1f} iters")
    print(f"  Learned AMG        : mean {mean_ai:.1f} iters, failures={fail_ai}/25 "
          f"({100*(1 - mean_ai/mean_sa):.1f}% fewer vs SA-AMG, {100*(1 - mean_ai/mean_sa2):.1f}% fewer vs 2-Pass SA, "
          f"{100*(1 - mean_ai/mean_ua):.1f}% fewer vs UA-AMG, {mean_jac/mean_ai:.1f}x fewer vs Jacobi)")

    # ------------------------------------------------------------------
    # 3. Benchmark 2: Zero-shot mesh scaling (48^2 -> 224^2) + RTX 5060 Ti Warp GPU timing
    # ------------------------------------------------------------------
    scaling_rows = []
    geom_scale = CutGeometry("ellipse", (0.48, 0.52, 0.21, 0.13, 0.6))
    for nx in (48, 64, 96, 128, 192, 224):
        prob = assemble_cutcell_problem(
            nx=nx,
            geometry=geom_scale,
            anisotropy=50.0,
            angle=0.75,
            contrast=4.0,
            hetero_seed=202,
            force_sliver_alpha=1e-5,
        )
        inv_d = np.where(prob.A.diagonal() > 1e-30, 1.0 / prob.A.diagonal(), 0.0)
        res_jac = min(
            [pcg_solve(prob.A, prob.b, precond=lambda r: inv_d * r, rtol=1e-10, maxiter=2500) for _ in range(2)],
            key=lambda r: r.wall_time_s,
        )

        _, _, P0 = build_classical_aggregates(prob.grid_ij, coarsen_factor=coarsen_factor)
        P_sa, _ = build_base_sa_prolongator(prob.A, P0, prob.dof_is_dirichlet, smooth_passes=1)
        pre_sa, _ = two_level_amg_preconditioner(prob.A, P_sa, smoother="chebyshev", nu=2)
        res_sa = min(
            [pcg_solve(prob.A, prob.b, precond=pre_sa, rtol=1e-10, maxiter=400) for _ in range(2)],
            key=lambda r: r.wall_time_s,
        )

        P_sa2, _ = build_base_sa_prolongator(prob.A, P0, prob.dof_is_dirichlet, smooth_passes=smooth_passes)
        pre_sa2, _ = two_level_amg_preconditioner(prob.A, P_sa2, smoother="chebyshev", nu=2)
        res_sa2 = pcg_solve(prob.A, prob.b, precond=pre_sa2, rtol=1e-10, maxiter=400)

        pre_ai_cpu, P_ai, A_c_ai, w_diag, poly = learned_two_level_preconditioner(
            prob, model, coarsen_factor=coarsen_factor, smooth_passes=smooth_passes
        )
        res_ai_cpu = min(
            [pcg_solve(prob.A, prob.b, precond=pre_ai_cpu, rtol=1e-10, maxiter=400) for _ in range(2)],
            key=lambda r: r.wall_time_s,
        )

        # Device-resident NVIDIA Warp GPU solve (reduced host sync check_every=4)
        A_wp = WarpCSRMatrix(prob.A, device=wdev)
        pre_wp = WarpTwoLevelPreconditioner(A_wp, P_ai, A_c_ai, w_diag, poly, device=wdev)
        _ = warp_gpu_pcg_solve(A_wp, prob.b, precond_fn=pre_wp.apply, rtol=1e-10, maxiter=400, warmup=True, check_every=4)
        gpu_times = []
        res_wp = None
        for _ in range(3):
            res_wp = warp_gpu_pcg_solve(A_wp, prob.b, precond_fn=pre_wp.apply, rtol=1e-10, maxiter=400, warmup=False, check_every=4)
            gpu_times.append(res_wp.wall_time_s)
        best_gpu_s = float(min(gpu_times))

        inv_d_t = torch.as_tensor(inv_d, dtype=torch.float64, device=A_wp.torch_device)
        _ = warp_gpu_pcg_solve(A_wp, prob.b, precond_fn=lambda r: inv_d_t * r, rtol=1e-10, maxiter=2500, warmup=True, check_every=10)
        res_jac_gpu = warp_gpu_pcg_solve(A_wp, prob.b, precond_fn=lambda r: inv_d_t * r, rtol=1e-10, maxiter=2500, warmup=False, check_every=10)

        row = {
            "nx": nx,
            "n_dof": int(prob.A.shape[0]),
            "n_coarse": int(A_c_ai.shape[0]),
            "nnz": int(prob.A.nnz),
            "jacobi_iters": res_jac.iterations,
            "jacobi_cpu_ms": res_jac.wall_time_s * 1e3,
            "jacobi_gpu_ms": res_jac_gpu.wall_time_s * 1e3,
            "sa_iters": res_sa.iterations,
            "sa_cpu_ms": res_sa.wall_time_s * 1e3,
            "sa2_iters": res_sa2.iterations,
            "sa2_cpu_ms": res_sa2.wall_time_s * 1e3,
            "ai_iters": res_ai_cpu.iterations,
            "ai_cpu_ms": res_ai_cpu.wall_time_s * 1e3,
            "ai_gpu_ms": best_gpu_s * 1e3,
            "gpu_mem_mb": pre_wp.memory_bytes / (1024 ** 2),
            "speedup_vs_cpu_jacobi": res_jac.wall_time_s / max(best_gpu_s, 1e-9),
            "speedup_vs_cpu_sa": res_sa.wall_time_s / max(best_gpu_s, 1e-9),
            "speedup_vs_gpu_jacobi": res_jac_gpu.wall_time_s / max(best_gpu_s, 1e-9),
            "hist_jac": res_jac.residual_history[:200],
            "hist_sa": res_sa.residual_history,
            "hist_sa2": res_sa2.residual_history,
            "hist_ai": res_ai_cpu.residual_history,
        }
        scaling_rows.append(row)
        print(
            f"  nx={nx:3d} (n={row['n_dof']:5d}, nc={row['n_coarse']:4d}): "
            f"Jac={row['jacobi_iters']:4d} ({row['jacobi_cpu_ms']:6.1f}ms) | "
            f"SA={row['sa_iters']:2d} ({row['sa_cpu_ms']:5.1f}ms) | "
            f"SA2={row['sa2_iters']:2d} | "
            f"AI={row['ai_iters']:2d} ({row['ai_cpu_ms']:5.1f}ms CPU, {row['ai_gpu_ms']:5.2f}ms Warp GPU, {row['gpu_mem_mb']:.1f}MB, "
            f"{row['speedup_vs_cpu_jacobi']:.1f}x vs CPU Jac, {row['speedup_vs_cpu_sa']:.2f}x vs CPU SA)"
        )

    # ------------------------------------------------------------------
    # 4. Benchmark 3: Hybrid Neural Operator (FNO) + learned-AMG PCG
    # ------------------------------------------------------------------
    fno_train = [
        assemble_cutcell_problem(
            nx=32,
            geometry=CutGeometry("circle", (0.50, 0.50, 0.19)),
            anisotropy=ani,
            angle=ang,
            contrast=1.0,
        )
        for ani in (10.0, 20.0, 35.0, 50.0)
        for ang in (0.15, 0.45, 0.75, 1.05, 1.35)
    ]
    fno = train_fno_warmstarter(fno_train, epochs=220, lr=3e-3, device=device, seed=0)
    fno_test_prob = assemble_cutcell_problem(
        nx=32, geometry=CutGeometry("circle", (0.50, 0.50, 0.19)), anisotropy=30.0, angle=0.6, contrast=1.0
    )
    pre_ai_f, _, _, _, _ = learned_two_level_preconditioner(
        fno_test_prob, model, coarsen_factor=coarsen_factor, smooth_passes=smooth_passes
    )
    res_cold = pcg_solve(fno_test_prob.A, fno_test_prob.b, precond=pre_ai_f, rtol=1e-10, maxiter=200)
    x0_fno = predict_fno_warmstart(fno, fno_test_prob, fno_test_prob.b, device=device)
    fno_standalone_rel = float(
        np.linalg.norm(fno_test_prob.b - fno_test_prob.A @ x0_fno) / np.linalg.norm(fno_test_prob.b)
    )
    fno_standalone_l2 = float(np.linalg.norm(x0_fno - res_cold.x) / np.linalg.norm(res_cold.x))
    res_hybrid = pcg_solve(fno_test_prob.A, fno_test_prob.b, precond=pre_ai_f, x0=x0_fno, rtol=1e-10, maxiter=200)
    print(
        f"\nHybrid FNO + learned-AMG PCG (unseen angle/anisotropy): "
        f"standalone FNO rel_res={fno_standalone_rel:.2e} (L2 err={fno_standalone_l2:.2e}) | "
        f"cold learned AMG={res_cold.iterations} iters -> hybrid FNO+learned AMG={res_hybrid.iterations} iters (rel_res={res_hybrid.rel_residual:.2e})"
    )

    # ------------------------------------------------------------------
    # 5. Benchmark 4: JAX custom_vjp Inverse Design on GPU
    # ------------------------------------------------------------------
    inv_prob = assemble_cutcell_problem(
        nx=20, geometry=CutGeometry("circle", (0.52, 0.48, 0.18)), anisotropy=1.0
    )
    inv_res = run_jax_inverse_design(inv_prob, n_steps=80, lr=0.22, reg_smooth=1e-4)
    print(
        f"\nJAX custom_vjp Inverse Design ({len(inv_res.kappa_true)} unknown element diffusivities, GPU): "
        f"FD grad rel err={inv_res.implicit_grad_rel_err:.2e}, "
        f"state L2 err={inv_res.rel_l2_state_error:.3e}, "
        f"kappa L2 err={inv_res.rel_l2_kappa_error:.3e}, time={inv_res.wall_time_s:.2f} s"
    )

    # ------------------------------------------------------------------
    # 6. Benchmark 5: MMS Order & Sliver Conditioning Verification
    # ------------------------------------------------------------------
    u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    rhs_ex = lambda x, y: 2.0 * (np.pi ** 2) * np.sin(np.pi * x) * np.sin(np.pi * y)
    mms_geom = CutGeometry("oblique", (-np.pi / 4.0, 0.0))
    mms_hs, mms_errs = [], []
    for nx in (12, 24, 48, 96):
        p_m = assemble_cutcell_problem(
            nx=nx, geometry=mms_geom, anisotropy=1.0, angle=0.0, dirichlet_bc="mms", rhs_fn=rhs_ex, u_exact_fn=u_ex
        )
        r_m = pcg_solve(p_m.A, p_m.b, rtol=1e-12, maxiter=1200)
        e_m = r_m.x - p_m.u_exact
        mms_hs.append(float(p_m.h))
        mms_errs.append(float(np.sqrt(max(e_m @ (p_m.M @ e_m), 0.0))))
    mms_orders = [
        float(np.log(mms_errs[i] / mms_errs[i + 1]) / np.log(mms_hs[i] / mms_hs[i + 1]))
        for i in range(len(mms_hs) - 1)
    ]

    # Sliver conditioning comparison (raw vs aggregated)
    cond_rows = []
    for sliv in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        p_s = assemble_cutcell_problem(
            nx=16, geometry=CutGeometry("oblique", (0.28, 0.17)), anisotropy=1.0, force_sliver_alpha=sliv
        )
        er = np.linalg.eigvalsh(p_s.M_raw.toarray())
        ea = np.linalg.eigvalsh(p_s.M.toarray())
        cond_rows.append(
            {
                "sliver_alpha": sliv,
                "cond_raw": float(er[-1] / max(er[0], 1e-30)),
                "cond_agg": float(ea[-1] / max(ea[0], 1e-30)),
            }
        )
    print(f"\nMMS L2 convergence orders (12->24->48->96): {[round(o, 2) for o in mms_orders]}")
    print(f"Sliver 1e-5 mass cond: raw={cond_rows[-1]['cond_raw']:.2e} vs aggregated={cond_rows[-1]['cond_agg']:.2f}")

    # Save complete benchmark payload
    payload = {
        "hardware": {"gpu_name": gpu_name, "warp_device": wdev, "torch_version": torch.__version__},
        "training": {"time_s": train_time_s, "epochs": len(train_losses), "losses": train_losses},
        "unseen_25_summary": {
            "mean_jacobi_iters": mean_jac,
            "mean_ua_iters": mean_ua,
            "mean_sa_iters": mean_sa,
            "mean_sa2_iters": mean_sa2,
            "mean_ai_iters": mean_ai,
            "pct_reduction_vs_sa": 100.0 * (1.0 - mean_ai / mean_sa),
            "pct_reduction_vs_sa2": 100.0 * (1.0 - mean_ai / mean_sa2),
            "pct_reduction_vs_ua": 100.0 * (1.0 - mean_ai / mean_ua),
            "ratio_vs_jacobi": mean_jac / mean_ai,
            "failures_jacobi": fail_jac,
            "failures_sa": fail_sa,
            "failures_ai": fail_ai,
            "max_conservation_res": max(c["conservation_res"] for c in unseen_cases),
            "max_pu_err": max(c["pu_err"] for c in unseen_cases),
        },
        "unseen_25_cases": unseen_cases,
        "online_controller": {
            "failures": ctrl_failures,
            "escalations": ctrl_escalations,
            "records": ctrl_records,
        },
        "mesh_scaling": scaling_rows,
        "hybrid_fno": {
            "standalone_rel_res": fno_standalone_rel,
            "standalone_l2_err": fno_standalone_l2,
            "cold_iters": res_cold.iterations,
            "hybrid_iters": res_hybrid.iterations,
            "hybrid_rel_res": res_hybrid.rel_residual,
            "cold_hist": res_cold.residual_history,
            "hybrid_hist": res_hybrid.residual_history,
        },
        "inverse_design_jax": {
            "n_elem": int(len(inv_res.kappa_true)),
            "implicit_grad_rel_err": inv_res.implicit_grad_rel_err,
            "rel_l2_kappa_error": inv_res.rel_l2_kappa_error,
            "rel_l2_state_error": inv_res.rel_l2_state_error,
            "wall_time_s": inv_res.wall_time_s,
            "loss_history": inv_res.loss_history,
            "kappa_true": inv_res.kappa_true.tolist(),
            "kappa_recovered": inv_res.kappa_recovered.tolist(),
            "elem_centers": inv_prob.coords.tolist(),
            "cell_centers_j": [int(j) for j, _ in np.argwhere(inv_prob.cell_alpha > 0)],
            "cell_centers_i": [int(i) for _, i in np.argwhere(inv_prob.cell_alpha > 0)],
            "nx": inv_prob.nx,
        },
        "mms": {"hs": mms_hs, "errs": mms_errs, "orders": mms_orders},
        "sliver_conditioning": cond_rows,
    }
    with open(out_dir / "benchmark_results.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved results to {out_dir / 'benchmark_results.json'}")


if __name__ == "__main__":
    main()
