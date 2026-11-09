"""Функции потерь (QLIKE, MSE по log RV) и тест Диболда–Мариано с оценкой Ньюи–Уэста и поправкой HLN."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats

Alternative = Literal["two-sided", "less", "greater"]


def floor_from_train(rv_train: ArrayLike, frac: float = 0.5) -> float:
    """Нижняя граница прогноза: frac * min положительного RV на обучающей части фолда."""
    x = np.asarray(rv_train, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if x.size == 0:
        raise ValueError("В обучающей выборке нет положительных RV")
    if not 0.0 < frac <= 1.0:
        raise ValueError("frac должен лежать в (0, 1]")
    return float(frac * x.min())


def _check(y: ArrayLike, floor: float) -> None:
    if not (np.isfinite(floor) and floor > 0):
        raise ValueError("floor должен быть конечным и положительным")
    arr = np.asarray(y, dtype=float)
    if np.any(arr[np.isfinite(arr)] <= 0):
        raise ValueError("Реализованное RV должно быть строго положительным (нулевые значения убирают на этапе целей)")


def clip_forecast(yhat: ArrayLike, floor: float):
    """max(yhat, floor); NaN сохраняются."""
    return np.maximum(yhat, floor)


def n_floored(yhat: ArrayLike, floor: float) -> int:
    """Число прогнозов, не превышающих нижнюю границу (нулевые, отрицательные и срезанные)."""
    a = np.asarray(yhat, dtype=float)
    return int(np.sum(np.isfinite(a) & (a <= floor)))


def qlike_loss(y: ArrayLike, yhat: ArrayLike, floor: float):
    """Поэлементный QLIKE на уровнях: r - ln r - 1, r = y / max(yhat, floor). NaN сохраняются."""
    _check(y, floor)
    r = y / clip_forecast(yhat, floor)
    return r - np.log(r) - 1.0


def mse_log_loss(y: ArrayLike, yhat: ArrayLike, floor: float):
    """Поэлементная квадратичная потеря по логарифму: (ln y - ln max(yhat, floor))^2."""
    _check(y, floor)
    return (np.log(y) - np.log(clip_forecast(yhat, floor))) ** 2


def mean_loss(loss: ArrayLike) -> float:
    """Среднее по конечным значениям; ошибка, если их нет."""
    a = np.asarray(loss, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        raise ValueError("Нет конечных значений потерь")
    return float(a.mean())


def qlike(y: ArrayLike, yhat: ArrayLike, floor: float) -> float:
    """Средний QLIKE."""
    return mean_loss(qlike_loss(y, yhat, floor))


def mse_log(y: ArrayLike, yhat: ArrayLike, floor: float) -> float:
    """Средняя MSE по log RV."""
    return mean_loss(mse_log_loss(y, yhat, floor))


def retransform_lognormal(mu_hat: ArrayLike, s2: float):
    """Возврат в уровни при гауссовых остатках: exp(mu_hat + s2 / 2); s2 оценивается на обучении."""
    if not (np.isfinite(s2) and s2 >= 0):
        raise ValueError("s2 должна быть конечной и неотрицательной")
    return np.exp(np.asarray(mu_hat, dtype=float) + 0.5 * s2)


def newey_west_variance(d: ArrayLike, lags: int) -> float:
    """Долгосрочная дисперсия ряда d: g0 + 2 sum_{k=1}^{lags} (1 - k/(lags+1)) g_k (ядро Бартлетта)."""
    x = np.asarray(d, dtype=float)
    n = x.size
    xc = x - x.mean()
    v = float(xc @ xc) / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2.0 * (1.0 - k / (lags + 1.0)) * float(xc[k:] @ xc[:-k]) / n
    return v


@dataclass(frozen=True)
class DMResult:
    """stat — статистика (с поправкой HLN, если hln); pvalue; sign = sign(mean_diff): -1 — потери модели 1 меньше."""

    stat: float
    pvalue: float
    sign: int
    mean_diff: float
    n: int
    lags: int
    hln: bool


def _winsorize(d: np.ndarray, q: float) -> np.ndarray:
    lo, hi = np.quantile(d, [q, 1.0 - q])
    return np.clip(d, lo, hi)


def dm_from_diff(d: ArrayLike, h: int = 1, *, hln: bool = True, alternative: Alternative = "two-sided",
                 winsorize: float | None = None) -> DMResult:
    """Тест H0: E d_t = 0 по ряду разностей потерь d_t = L1_t - L2_t (упорядоченному по времени).

    Дисперсия среднего: V = Ньюи–Уэст(h-1 лагов)/n. Статистика DM = mean(d)/sqrt(V); при hln умножается на
    sqrt((n + 1 - 2h + h(h-1)/n)/n) и сравнивается с t(n-1), иначе с N(0,1). winsorize=q обрезает d по квантилям q и 1-q.
    """
    if h < 1:
        raise ValueError("h должен быть >= 1")
    if winsorize is not None and not 0.0 < winsorize < 0.5:
        raise ValueError("winsorize должен лежать в (0, 0.5)")
    x = np.asarray(d, dtype=float)
    x = x[np.isfinite(x)]
    n, lags = x.size, h - 1
    nan = DMResult(float("nan"), float("nan"), 0, float("nan"), n, lags, hln)
    if n < 3:
        return nan
    if winsorize is not None:
        x = _winsorize(x, winsorize)
    dbar = float(x.mean())
    sign = int(np.sign(dbar))
    v = newey_west_variance(x, lags)
    scale = (n + 1 - 2 * h + h * (h - 1) / n) / n
    if v <= 1e-300 * max(1.0, dbar * dbar) or (hln and scale <= 0):
        warnings.warn("Оценка дисперсии разности потерь равна нулю; статистика не определена", RuntimeWarning, stacklevel=2)
        return DMResult(float("nan"), float("nan"), sign, dbar, n, lags, hln)
    stat = dbar / np.sqrt(v / n)
    if hln:
        stat *= np.sqrt(scale)
    dist = stats.t(df=n - 1) if hln else stats.norm()
    p = {"two-sided": 2.0 * dist.sf(abs(stat)), "less": dist.cdf(stat), "greater": dist.sf(stat)}[alternative]
    return DMResult(float(stat), float(p), sign, dbar, n, lags, hln)


def dm_test(loss1: ArrayLike, loss2: ArrayLike, h: int = 1, **kw) -> DMResult:
    """DM-тест по двум рядам потерь одинаковой длины и порядка (пары с NaN отбрасываются)."""
    a, b = np.asarray(loss1, dtype=float), np.asarray(loss2, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Ряды потерь должны быть одномерными и одинаковой длины")
    return dm_from_diff(a - b, h, **kw)


def dm_panel(loss1: pd.DataFrame, loss2: pd.DataFrame, h: int = 1, **kw) -> DMResult:
    """DM-тест по кросс-секционному среднему разности потерь (колонки — тикеры, индекс — даты).

    Усреднение по тикерам учитывает общую компоненту: тест применяется к одному ряду по датам.
    """
    d = (loss1 - loss2.reindex_like(loss1)).sort_index()
    return dm_from_diff(d.mean(axis=1, skipna=True).dropna().to_numpy(), h, **kw)
