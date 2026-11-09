"""Общие фикстуры тестов."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest


def simulate_garch11(n: int, omega: float = 2e-6, alpha: float = 0.08, beta: float = 0.90,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GARCH(1,1) с нормальными инновациями: возвращает (r, sigma2, z); sigma2[t] известна в t-1."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    s2 = np.empty(n)
    r = np.empty(n)
    s2[0] = omega / (1.0 - alpha - beta)
    for t in range(n):
        if t:
            s2[t] = omega + alpha * r[t - 1] ** 2 + beta * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * z[t]
    return r, s2, z


@pytest.fixture(scope="session")
def garch_sim() -> Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]]:
    return simulate_garch11
