from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np


@dataclass
class OptimizationResult:
    weights: np.ndarray
    objective_value: float
    status: str


def solve_elastic_net_mean_variance(
    mu: np.ndarray,
    sigma: np.ndarray,
    lambda1: float,
    lambda2: float,
    target_return: float,
    long_only: bool = False,
    solver: str | None = None,
) -> OptimizationResult:
    n_assets = len(mu)
    weights = cp.Variable(n_assets)
    objective = (
        0.5 * cp.quad_form(weights, sigma)
        + lambda1 * cp.norm1(weights)
        + 0.5 * lambda2 * cp.sum_squares(weights)
    )
    constraints = [
        cp.sum(weights) == 1,
        weights @ mu >= target_return,
    ]
    if long_only:
        constraints.append(weights >= 0)

    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(solver=solver)

    if weights.value is None:
        raise RuntimeError(f"Optimization failed with status={problem.status}")

    return OptimizationResult(
        weights=np.asarray(weights.value).reshape(-1),
        objective_value=float(problem.value) if problem.value is not None else float("nan"),  # type: ignore[arg-type]
        status=problem.status,
    )
