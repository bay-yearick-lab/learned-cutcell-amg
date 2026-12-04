"""Finite-difference gradient checks for PyTorch & JAX custom_vjp implicit differentiation."""

import numpy as np
import scipy.sparse.linalg as spla
import torch

from learned_cutcell_amg.cutcell import CutGeometry, assemble_cutcell_problem
from learned_cutcell_amg.implicit_diff import (
    ParametricCutCellOperator,
    build_jax_implicit_solver,
    pytorch_implicit_solve,
    run_jax_inverse_design,
)


def test_pytorch_implicit_adjoint_gradient_matches_fd():
    prob = assemble_cutcell_problem(nx=10, geometry=CutGeometry("circle", (0.5, 0.5, 0.2)), anisotropy=1.0)
    op = ParametricCutCellOperator(prob)
    solver = lambda A, b: spla.spsolve(A.tocsc(), b)

    rng = np.random.default_rng(11)
    k0_np = np.exp(0.3 * rng.standard_normal(op.n_elem))
    b_np = prob.b.copy()
    b_np[prob.dof_is_dirichlet] = 0.0
    w_obj = rng.standard_normal(op.n_dof)

    k_t = torch.tensor(k0_np, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(b_np, dtype=torch.float64, requires_grad=True)
    u_t = pytorch_implicit_solve(k_t, b_t, op, solver)
    loss = 0.5 * torch.sum((u_t - torch.tensor(w_obj, dtype=torch.float64)) ** 2)
    loss.backward()

    grad_k = k_t.grad.detach().numpy()
    v = rng.standard_normal(op.n_elem)
    v /= np.linalg.norm(v)
    eps = 1e-6

    def f_eval(k_arr):
        u = solver(op(k_arr), b_np)
        return 0.5 * float(np.sum((u - w_obj) ** 2))

    fd = (f_eval(k0_np + eps * v) - f_eval(k0_np - eps * v)) / (2.0 * eps)
    ad = float(np.dot(grad_k, v))
    rel_err = abs(ad - fd) / max(abs(fd), 1e-12)
    assert rel_err < 1e-6


def test_jax_custom_vjp_gradient_and_inverse_design():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    prob = assemble_cutcell_problem(nx=12, geometry=CutGeometry("circle", (0.5, 0.5, 0.18)), anisotropy=1.0)
    res = run_jax_inverse_design(prob, n_steps=35, lr=0.25, reg_smooth=1e-4)

    # Exact float64 gradient verification against finite differences
    assert res.implicit_grad_rel_err < 1e-6
    # Optimization substantially reduces state error and recovers diffusivity field
    assert res.loss_history[-1] < 0.05 * res.loss_history[0]
    assert res.rel_l2_state_error < 0.05
