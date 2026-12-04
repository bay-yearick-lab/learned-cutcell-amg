"""Structure-preserving AI-guided AMG and differentiable cut-cell PDE solvers."""

from .cutcell import CutCellProblem, CutGeometry, assemble_cutcell_problem
from .solvers import (
    SolveResult,
    pcg_solve,
    two_level_amg_preconditioner,
    build_classical_aggregates,
    build_classical_prolongation,
)

__all__ = [
    "CutCellProblem",
    "CutGeometry",
    "assemble_cutcell_problem",
    "SolveResult",
    "pcg_solve",
    "two_level_amg_preconditioner",
    "build_classical_aggregates",
    "build_classical_prolongation",
]
