"""Reconstruct only from measured quadrature statistics and shape/scale metadata."""

import numpy as np

from .compiler import OpticalPlan


def decode(plan: OpticalPlan, covariance: np.ndarray) -> np.ndarray:
    n = plan.circuit.n_modes
    covariance = np.asarray(covariance)
    if covariance.shape != (n, n) or not np.isfinite(covariance).all():
        raise ValueError("invalid homodyne covariance")
    values = covariance[: plan.rows, -plan.columns :] * 2.0
    # The first target P and the preceding X carry the difference and sum.
    values[:, 0] = (values[:, 0] + 2.0 * covariance[: plan.rows, -plan.columns - 1]) * np.sqrt(0.5)
    return np.ldexp(values, plan.exponent)
