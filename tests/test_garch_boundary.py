"""Тесты граничных (IGARCH) оценок GARCH: допуск единичного корня и предельная формула прогноза."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rv_moex.models import baselines as B


def _frame(r: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"ret_day": r, "rv": r**2, "is_complete": True},
                        index=pd.bdate_range("2023-01-02", periods=len(r)))


def _fit_with(monkeypatch, params: dict, h: int, frame: pd.DataFrame, n_train: int = 800):
    monkeypatch.setattr(B, "fit_garch11_scipy", lambda r_pct: params)
    m = B.GarchRV(h, backend="scipy").fit(frame.iloc[:n_train])
    return m, m.predict(frame.iloc[n_train:])


@pytest.mark.parametrize("excess", [1.4e-11, 0.0, -1e-10, -5e-7])
def test_boundary_estimates_are_accepted(garch_sim, monkeypatch, excess: float) -> None:
    r, _, _ = garch_sim(1200, seed=31)
    a = 0.0523077154432
    params = {"omega": 0.009, "alpha": a, "beta": 1.0 - a + excess}
    m, out = _fit_with(monkeypatch, params, 1, _frame(r))
    assert m.unit_root_ and np.isfinite(out.to_numpy()).all() and (out > 0).all()


def test_unit_root_forecast_formulas(garch_sim, monkeypatch) -> None:
    r, _, _ = garch_sim(1200, seed=32)
    params = {"omega": 0.009, "alpha": 0.05, "beta": 0.95 + 1e-11}
    fr = _frame(r)
    m1, f1 = _fit_with(monkeypatch, params, 1, fr)
    m5, f5 = _fit_with(monkeypatch, params, 5, fr)
    rp = r[:1200] * 100.0
    s_next = B.garch_filter(rp, params["omega"], params["alpha"], params["beta"], float(np.mean(rp[:800] ** 2)))
    assert f1.to_numpy() == pytest.approx(s_next[800:] / 1e4, rel=1e-12)
    assert f5.to_numpy() == pytest.approx((s_next[800:] + 2.0 * params["omega"]) / 1e4, rel=1e-12)


def test_unit_root_limit_is_continuous(garch_sim, monkeypatch) -> None:
    r, _, _ = garch_sim(1200, seed=33)
    fr = _frame(r)
    near = {"omega": 0.009, "alpha": 0.05, "beta": 0.95 - 1e-4}
    m, f5 = _fit_with(monkeypatch, near, 5, fr)
    assert not m.unit_root_
    rp = r * 100.0
    s_next = B.garch_filter(rp, near["omega"], near["alpha"], near["beta"], float(np.mean(rp[:800] ** 2)))
    limit = (s_next[800:] + 2.0 * near["omega"]) / 1e4
    assert f5.to_numpy() == pytest.approx(limit, rel=1e-3)


@pytest.mark.parametrize("params", [
    {"omega": 0.009, "alpha": 0.06, "beta": 0.95},
    {"omega": 0.0, "alpha": 0.05, "beta": 0.9},
    {"omega": 0.009, "alpha": -0.01, "beta": 0.9},
])
def test_invalid_estimates_still_rejected(garch_sim, monkeypatch, params: dict) -> None:
    r, _, _ = garch_sim(1200, seed=34)
    monkeypatch.setattr(B, "fit_garch11_scipy", lambda r_pct: params)
    with pytest.raises(B.GarchFitError):
        B.GarchRV(1, backend="scipy").fit(_frame(r).iloc[:800])


def test_stationary_fit_is_not_flagged(garch_sim) -> None:
    r, _, _ = garch_sim(3000, seed=35)
    m = B.GarchRV(1, backend="scipy").fit(_frame(r).iloc[:2000])
    assert not m.unit_root_
