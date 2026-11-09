"""Ориентиры прогноза RV: наивный, HAR-RV, log-HAR, GARCH(1,1). Единый интерфейс fit(train) / predict(test).

Модели обучаются отдельно по тикеру. train и test — таблицы одного тикера с DatetimeIndex (дата момента прогноза t).
Цель: y_rv_h{h} = mean(RV_{t+1..t+h}) (см. cv.add_targets). predict возвращает прогноз RV (дисперсии) в уровнях.
"""
from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, Literal, Self

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

from rv_moex.metrics import retransform_lognormal

PCT = 100.0
MIN_TRAIN = 60
MIN_GARCH_OBS = 250
UNIT_ROOT_TOL = 1e-6


class GarchFitError(RuntimeError):
    """GARCH не оценён: нет сходимости или нарушены ограничения (omega>0, alpha,beta>=0, alpha+beta<=1+tol)."""


def _require(df: pd.DataFrame, cols: Sequence[str]) -> None:
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise KeyError(f"В таблице нет колонок: {miss}")


class Forecaster(ABC):
    """Базовый класс: fit(train) -> self; predict(test, context=None) -> Series прогнозов RV в уровнях."""

    horizon: int

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> Self: ...

    @abstractmethod
    def predict(self, test: pd.DataFrame, context: pd.DataFrame | None = None) -> pd.Series: ...


class NaiveRV(Forecaster):
    """Наивный прогноз: RV_{t+h} предсказывается значением признака source (rv_1 или rv_5)."""

    def __init__(self, horizon: int = 1, source: Literal["rv_1", "rv_5"] = "rv_1") -> None:
        self.horizon, self.source = horizon, source

    @property
    def name(self) -> str:
        return f"naive_{self.source.split('_')[1]}"

    def fit(self, train: pd.DataFrame) -> Self:
        _require(train, [self.source])
        return self

    def predict(self, test: pd.DataFrame, context: pd.DataFrame | None = None) -> pd.Series:
        _require(test, [self.source])
        return test[self.source].astype(float).rename(self.name)


class HAR(Forecaster):
    """HAR-RV (МНК): y = b0 + b_d x_1 + b_w x_5 + b_m x_22 + e.

    log=False: признаки и цель в уровнях. log=True: признаки log_rv_k, цель y_log_rv_h{h}; прогноз
    возвращается в уровни как exp(mu + s2/2) (bias_correction=True) или exp(mu).
    """

    def __init__(self, horizon: int = 1, log: bool = False, bias_correction: bool = True) -> None:
        self.horizon, self.log, self.bias_correction = horizon, log, bias_correction
        pre = "log_rv" if log else "rv"
        self._cols = [f"{pre}_{k}" for k in (1, 5, 22)]
        self._target = f"y_log_rv_h{horizon}" if log else f"y_rv_h{horizon}"
        self.coef_: pd.Series | None = None
        self.s2_: float = float("nan")
        self.n_: int = 0

    @property
    def name(self) -> str:
        return "log_har" if self.log and self.bias_correction else ("log_har_median" if self.log else "har")

    def fit(self, train: pd.DataFrame) -> Self:
        _require(train, [*self._cols, self._target])
        data = train[[*self._cols, self._target]].astype(float)
        data = data[np.isfinite(data.to_numpy()).all(axis=1)]
        if len(data) < MIN_TRAIN:
            raise ValueError(f"Слишком мало обучающих наблюдений: {len(data)} < {MIN_TRAIN}")
        X = np.column_stack([np.ones(len(data)), data[self._cols].to_numpy()])
        y = data[self._target].to_numpy()
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        self.coef_ = pd.Series(beta, index=["const", *self._cols])
        self.s2_ = float(resid @ resid / (len(y) - X.shape[1]))
        self.n_ = len(y)
        return self

    def predict(self, test: pd.DataFrame, context: pd.DataFrame | None = None) -> pd.Series:
        if self.coef_ is None:
            raise RuntimeError("Сначала вызовите fit")
        _require(test, self._cols)
        X = test[self._cols].astype(float).to_numpy()
        lin = self.coef_["const"] + X @ self.coef_[self._cols].to_numpy()
        out = retransform_lognormal(lin, self.s2_ if self.bias_correction else 0.0) if self.log else lin
        return pd.Series(out, index=test.index, name=self.name)


def garch_filter(r_pct: np.ndarray, omega: float, alpha: float, beta: float, s0: float) -> np.ndarray:
    """sigma2_next[i] = omega + alpha r_i^2 + beta sigma2_next[i-1]; sigma2_next[-1] := s0.

    Элемент i — прогноз условной дисперсии на шаг i+1, использующий доходности до i включительно.
    """
    u = omega + alpha * r_pct**2
    out, _ = lfilter([1.0], [1.0, -beta], u, zi=[beta * s0])
    return out


def fit_garch11_scipy(r_pct: np.ndarray) -> dict[str, float]:
    """Квази-ММП GARCH(1,1) с нулевым средним (нормальное квазиправдоподобие); r_pct — доходности в процентах."""
    v, s0 = float(np.var(r_pct)), float(np.mean(r_pct**2))

    def nll(p: np.ndarray) -> float:
        s2 = garch_filter(r_pct, p[0], p[1], p[2], s0)
        s2 = np.r_[s0, s2[:-1]]
        if not np.all(s2 > 0):
            return 1e12
        return 0.5 * float(np.sum(np.log(s2) + r_pct**2 / s2))

    cons = {"type": "ineq", "fun": lambda p: 0.9999 - p[1] - p[2]}
    best = None
    for a0, b0 in ((0.08, 0.90), (0.05, 0.93), (0.15, 0.80)):
        x0 = np.array([v * (1 - a0 - b0), a0, b0])
        res = minimize(nll, x0, method="SLSQP", bounds=[(1e-10 * v, 10 * v), (0.0, 1.0), (0.0, 1.0)],
                       constraints=[cons], options={"maxiter": 300, "ftol": 1e-10})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise GarchFitError("scipy: оптимизация не сошлась")
    return {"omega": float(best.x[0]), "alpha": float(best.x[1]), "beta": float(best.x[2])}


def fit_garch11_arch(r_pct: np.ndarray, dist: str = "normal") -> dict[str, float]:
    """Оценка GARCH(1,1) пакетом arch (среднее нулевое); возвращает omega, alpha, beta в шкале процентов."""
    from arch import arch_model

    res = arch_model(r_pct, mean="Zero", vol="GARCH", p=1, q=1, dist=dist, rescale=False).fit(
        disp="off", options={"maxiter": 1000})
    if res.convergence_flag != 0:
        raise GarchFitError(f"arch: нет сходимости (flag={res.convergence_flag})")
    p = res.params
    return {"omega": float(p["omega"]), "alpha": float(p["alpha[1]"]), "beta": float(p["beta[1]"])}


class GarchRV(Forecaster):
    """GARCH(1,1) на дневной доходности основной сессии ret_day; прогноз RV_{t+1..t+h} = среднее условных дисперсий.

    Параметры оцениваются только по train. Для прогноза в момент t фильтр применяется к доходностям до t включительно
    (train, затем context — наблюдённые строки между train и test, например purged, затем test).
    calibrate=True умножает прогноз на c = mean(RV)/mean(sigma2_in-sample) по train.

    Граничные оценки |alpha + beta - 1| <= UNIT_ROOT_TOL (IGARCH) допускаются (unit_root_=True); прогноз на h шагов
    считается по пределу p -> 1: sigma2_{t+1|t} + omega * (h - 1) / 2.
    """

    def __init__(self, horizon: int = 1, dist: str = "normal", calibrate: bool = False,
                 backend: Literal["arch", "scipy"] = "arch") -> None:
        self.horizon, self.dist, self.calibrate, self.backend = horizon, dist, calibrate, backend
        self.params_: dict[str, float] | None = None
        self.scale_: float = 1.0
        self.unit_root_: bool = False
        self._s0 = float("nan")
        self._train_ret: pd.Series | None = None

    @property
    def name(self) -> str:
        base = "garch" if self.dist == "normal" else f"garch_{self.dist}"
        return base + ("_cal" if self.calibrate else "")

    @staticmethod
    def _returns(df: pd.DataFrame) -> pd.Series:
        _require(df, ["ret_day"])
        r = df["ret_day"].astype(float)
        if "is_complete" in df.columns:
            r = r.where(df["is_complete"].astype(bool))
        return r.dropna()

    def fit(self, train: pd.DataFrame) -> Self:
        r = self._returns(train).sort_index()
        if len(r) < MIN_GARCH_OBS:
            raise GarchFitError(f"Слишком мало доходностей: {len(r)} < {MIN_GARCH_OBS}")
        rp = r.to_numpy() * PCT
        est = fit_garch11_scipy if self.backend == "scipy" else (lambda x: fit_garch11_arch(x, self.dist))
        p = est(rp)
        pers = p["alpha"] + p["beta"]
        if not (p["omega"] > 0 and p["alpha"] >= 0 and p["beta"] >= 0 and pers <= 1.0 + UNIT_ROOT_TOL):
            raise GarchFitError(f"Недопустимые параметры: {p}")
        self.unit_root_ = bool(pers >= 1.0 - UNIT_ROOT_TOL)
        self.params_, self._s0, self._train_ret = p, float(np.mean(rp**2)), r
        self.scale_ = 1.0
        if self.calibrate:
            _require(train, ["rv"])
            s2 = pd.Series(np.r_[self._s0, garch_filter(rp, p["omega"], p["alpha"], p["beta"], self._s0)[:-1]] / PCT**2,
                           index=r.index)
            rv = train["rv"].astype(float)
            if "is_complete" in train.columns:
                rv = rv.where(train["is_complete"].astype(bool))
            both = pd.concat([rv, s2], axis=1, keys=["rv", "s2"]).dropna()
            self.scale_ = float(both["rv"].mean() / both["s2"].mean())
        return self

    def predict(self, test: pd.DataFrame, context: pd.DataFrame | None = None) -> pd.Series:
        if self.params_ is None or self._train_ret is None:
            raise RuntimeError("Сначала вызовите fit")
        parts = [self._train_ret] + [self._returns(d) for d in (context, test) if d is not None]
        r = pd.concat(parts)
        r = r[~r.index.duplicated(keep="first")].sort_index()
        r = r[r.index <= test.index.max()]
        p = self.params_
        s_next = garch_filter(r.to_numpy() * PCT, p["omega"], p["alpha"], p["beta"], self._s0)
        h = self.horizon
        if self.unit_root_:
            f_pct = s_next + p["omega"] * (h - 1) / 2.0
        else:
            pers = p["alpha"] + p["beta"]
            bar = p["omega"] / (1.0 - pers)
            g = (1.0 - pers**h) / (h * (1.0 - pers))
            f_pct = bar + (s_next - bar) * g
        f = f_pct / PCT**2 * self.scale_
        return pd.Series(f, index=r.index).reindex(test.index).rename(self.name)


def default_baselines(horizon: int, *, backend: Literal["arch", "scipy"] = "arch",
                      sensitivity: bool = False) -> dict[str, Callable[[], Forecaster]]:
    """Фабрики ориентиров для горизонта h (каждый вызов создаёт новую необученную модель)."""
    f: dict[str, Callable[[], Forecaster]] = {"naive_1": lambda: NaiveRV(horizon, "rv_1")}
    if horizon > 1:
        f["naive_5"] = lambda: NaiveRV(horizon, "rv_5")
    f["har"] = lambda: HAR(horizon)
    f["log_har"] = lambda: HAR(horizon, log=True)
    f["log_har_median"] = lambda: HAR(horizon, log=True, bias_correction=False)
    f["garch"] = lambda: GarchRV(horizon, backend=backend)
    f["garch_cal"] = lambda: GarchRV(horizon, calibrate=True, backend=backend)
    if sensitivity:
        f["garch_t"] = lambda: GarchRV(horizon, dist="t", backend=backend)
    return f
