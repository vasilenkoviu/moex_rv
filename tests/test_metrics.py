"""Тесты rv_moex.metrics: QLIKE, MSE по log RV, тест Диболда–Мариано."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from rv_moex import metrics as M

FLOOR = 1e-9


def test_qlike_zero_at_truth_and_known_value() -> None:
    y = np.array([1.0, 2.0, 4.0])
    assert M.qlike(y, y, FLOOR) == pytest.approx(0.0, abs=1e-15)
    r = 2.0
    assert M.qlike(np.array([2.0]), np.array([1.0]), FLOOR) == pytest.approx(r - np.log(r) - 1.0)


def test_floor_protects_zero_negative_and_nan() -> None:
    y = np.array([1e-4, 1e-4, 1e-4, 1e-4])
    yhat = np.array([0.0, -5.0, 1e-12, np.nan])
    loss = M.qlike_loss(y, yhat, 1e-6)
    expected = M.qlike_loss(y[:1], np.array([1e-6]), 1e-6)[0]
    assert np.isfinite(loss[:3]).all() and loss[:3] == pytest.approx(expected)
    assert np.isnan(loss[3])
    assert M.n_floored(yhat, 1e-6) == 3
    assert np.isfinite(M.mse_log_loss(y, yhat, 1e-6)[:3]).all()


def test_rejects_nonpositive_realization_and_bad_floor() -> None:
    with pytest.raises(ValueError):
        M.qlike_loss(np.array([0.0]), np.array([1.0]), FLOOR)
    with pytest.raises(ValueError):
        M.qlike_loss(np.array([1.0]), np.array([1.0]), 0.0)


def test_mse_log_known_value_and_scale_invariance() -> None:
    y = np.array([1.0, 4.0])
    yhat = np.array([2.0, 2.0])
    assert M.mse_log(y, yhat, FLOOR) == pytest.approx(np.log(2.0) ** 2)
    assert M.mse_log(100 * y, 100 * yhat, FLOOR) == pytest.approx(M.mse_log(y, yhat, FLOOR))
    assert M.qlike(100 * y, 100 * yhat, FLOOR) == pytest.approx(M.qlike(y, yhat, FLOOR))


def test_floor_from_train_and_retransform() -> None:
    assert M.floor_from_train(np.array([np.nan, 0.0, 4e-5, 1e-4])) == pytest.approx(2e-5)
    assert M.retransform_lognormal(np.array([0.0]), 0.5)[0] == pytest.approx(np.exp(0.25))
    with pytest.raises(ValueError):
        M.floor_from_train(np.array([0.0, np.nan]))


def test_qlike_true_variance_beats_distortions_on_garch(garch_sim) -> None:
    r, s2, z = garch_sim(60_000, seed=1)
    y = r**2
    base = M.qlike(y, s2, FLOOR)
    rng = np.random.default_rng(2)
    rivals = {f"scale{c}": c * s2 for c in (0.7, 0.85, 1.15, 1.4)}
    rivals["noise"] = s2 * np.exp(rng.normal(0, 0.3, s2.size))
    rivals["lag"] = np.r_[s2[0], s2[:-1]]
    rivals["const"] = np.full_like(s2, y.mean())
    for name, f in rivals.items():
        assert M.qlike(y, f, FLOOR) > base, name


def test_mse_log_optimal_scale_differs_from_one(garch_sim) -> None:
    r, s2, z = garch_sim(60_000, seed=3)
    y = r**2
    c_star = np.exp(np.mean(np.log(z**2)))
    assert c_star == pytest.approx(np.exp(-np.euler_gamma - np.log(2.0)), rel=0.05)
    assert M.mse_log(y, c_star * s2, FLOOR) < M.mse_log(y, s2, FLOOR)


def _nw_loop(d: np.ndarray, lags: int) -> float:
    n = len(d)
    dc = d - d.mean()
    g = [sum(dc[t] * dc[t - k] for t in range(k, n)) / n for k in range(lags + 1)]
    return g[0] + 2 * sum((1 - k / (lags + 1)) * g[k] for k in range(1, lags + 1))


@pytest.mark.parametrize("h", [1, 3, 5])
def test_dm_matches_manual_formula(h: int) -> None:
    rng = np.random.default_rng(h)
    d = rng.normal(0.1, 1.0, 120)
    n = len(d)
    res = M.dm_from_diff(d, h)
    v = _nw_loop(d, h - 1)
    dm = d.mean() / np.sqrt(v / n)
    hlnf = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    assert res.stat == pytest.approx(dm * hlnf, rel=1e-12)
    assert res.pvalue == pytest.approx(2 * stats.t.sf(abs(dm * hlnf), n - 1), rel=1e-12)
    assert res.lags == h - 1 and res.n == n and res.sign == int(np.sign(d.mean()))


def test_dm_h1_hln_equals_one_sample_t_test() -> None:
    d = np.random.default_rng(0).normal(0.05, 1.0, 80)
    res = M.dm_from_diff(d, 1)
    t = stats.ttest_1samp(d, 0.0)
    assert res.stat == pytest.approx(t.statistic, rel=1e-12) and res.pvalue == pytest.approx(t.pvalue, rel=1e-12)


def test_dm_antisymmetry_sign_and_alternative() -> None:
    rng = np.random.default_rng(4)
    l1, l2 = rng.gamma(2.0, 1.0, 200), rng.gamma(2.0, 1.0, 200) + 0.3
    a, b = M.dm_test(l1, l2, 5), M.dm_test(l2, l1, 5)
    assert a.stat == pytest.approx(-b.stat) and a.pvalue == pytest.approx(b.pvalue)
    assert a.sign == -b.sign == -1
    assert M.dm_test(l1, l2, 5, alternative="less").pvalue == pytest.approx(a.pvalue / 2)


@pytest.mark.parametrize("h", [1, 5])
def test_dm_detects_better_model_on_garch(garch_sim, h: int) -> None:
    r, s2, _ = garch_sim(2_000, seed=5)
    y = r**2
    good, bad = M.qlike_loss(y, s2, FLOOR), M.qlike_loss(y, 1.6 * s2, FLOOR)
    res = M.dm_test(good, bad, h)
    assert res.sign == -1 and res.stat < -3 and res.pvalue < 1e-3


@pytest.mark.parametrize("h", [1, 5])
def test_dm_size_under_null(h: int) -> None:
    rng = np.random.default_rng(10 + h)
    n, reps, rej = 500, 800, 0
    for _ in range(reps):
        e = rng.standard_normal(n + h - 1)
        d = np.convolve(e, np.ones(h), mode="valid")
        rej += M.dm_from_diff(d, h).pvalue < 0.05
    assert 0.02 <= rej / reps <= 0.10


def test_dm_equivalent_models_not_significant(garch_sim) -> None:
    r, s2, _ = garch_sim(2_000, seed=6)
    y = r**2
    rng = np.random.default_rng(7)
    f1 = s2 * np.exp(rng.normal(0, 0.1, s2.size))
    f2 = s2 * np.exp(rng.normal(0, 0.1, s2.size))
    res = M.dm_test(M.qlike_loss(y, f1, FLOOR), M.qlike_loss(y, f2, FLOOR), 1)
    assert res.pvalue > 0.01


def test_dm_nan_pairs_dropped_and_degenerate_cases() -> None:
    d = np.random.default_rng(1).normal(0.2, 1.0, 50)
    l2 = np.zeros(50)
    l1 = d.copy()
    l1[3] = np.nan
    assert M.dm_test(l1, l2, 1).n == 49
    with pytest.warns(RuntimeWarning):
        res = M.dm_from_diff(np.full(30, 0.5), 5)
    assert np.isnan(res.stat) and res.sign == 1
    assert np.isnan(M.dm_from_diff(np.array([1.0, 2.0]), 1).stat)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M.dm_from_diff(d, 5)


def test_dm_winsorize_limits_single_outlier() -> None:
    d = np.random.default_rng(2).normal(0.0, 1.0, 300)
    d[10] = 500.0
    raw, win = M.dm_from_diff(d, 1), M.dm_from_diff(d, 1, winsorize=0.01)
    assert abs(win.mean_diff) < abs(raw.mean_diff) and win.pvalue != raw.pvalue
    with pytest.raises(ValueError):
        M.dm_from_diff(d, 1, winsorize=0.6)


def test_dm_panel_uses_cross_sectional_mean() -> None:
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2025-01-01", periods=200)
    common = rng.normal(0.0, 1.0, (200, 1))
    d = pd.DataFrame(common + rng.normal(0.1, 0.2, (200, 4)), index=idx, columns=list("ABCD"))
    zeros = pd.DataFrame(0.0, index=idx, columns=d.columns)
    res = M.dm_panel(d, zeros, 1)
    assert res.n == 200 and res.mean_diff == pytest.approx(d.mean(axis=1).mean())
