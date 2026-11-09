"""Walk-forward валидация с расширяющимся окном, purging и недоступным отложенным периодом."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

SAMPLE_START = pd.Timestamp("2023-01-01")
HOLDOUT_START = pd.Timestamp("2026-05-01")


@dataclass(frozen=True)
class CVConfig:
    """horizon — h; initial_train — длина первого окна в торговых днях (включая purging);
    step — шаг переобучения; holdout_start — первая дата отложенного периода."""

    horizon: int = 1
    initial_train: int = 504
    step: int = 21
    sample_start: pd.Timestamp = SAMPLE_START
    holdout_start: pd.Timestamp = HOLDOUT_START

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError("horizon должен быть >= 1")
        if self.initial_train <= self.horizon:
            raise ValueError("initial_train должен превышать horizon")
        if self.step < 1:
            raise ValueError("step должен быть >= 1")
        if not self.sample_start < self.holdout_start:
            raise ValueError("sample_start должен быть раньше holdout_start")


@dataclass(frozen=True)
class Fold:
    """Один фолд. Все даты — моменты прогноза (origin) на общем календаре.

    train: origins обучения; purged: исключённые h-1 origins перед тестом;
    test: origins теста; target_end: дата цели последнего тестового origin.
    """

    k: int
    horizon: int
    train: pd.DatetimeIndex
    purged: pd.DatetimeIndex
    test: pd.DatetimeIndex
    target_end: pd.Timestamp

    @property
    def train_start(self) -> pd.Timestamp:
        return self.train[0]

    @property
    def train_end(self) -> pd.Timestamp:
        return self.train[-1]

    @property
    def test_start(self) -> pd.Timestamp:
        return self.test[0]

    @property
    def test_end(self) -> pd.Timestamp:
        return self.test[-1]

    def masks(self, index: pd.Index) -> tuple[np.ndarray, np.ndarray]:
        """Булевы маски (обучение, тест) для индекса с датами (DatetimeIndex или MultiIndex)."""
        dates = index.get_level_values("date") if isinstance(index, pd.MultiIndex) else index
        return np.asarray(dates.isin(self.train)), np.asarray(dates.isin(self.test))

    def __str__(self) -> str:
        return (f"Fold {self.k}: train {self.train_start:%Y-%m-%d}..{self.train_end:%Y-%m-%d} "
                f"({len(self.train)}), purge {len(self.purged)}, "
                f"test {self.test_start:%Y-%m-%d}..{self.test_end:%Y-%m-%d} ({len(self.test)}), "
                f"target_end {self.target_end:%Y-%m-%d}")


def dev_calendar(dates: Iterable[pd.Timestamp] | pd.Index, cfg: CVConfig) -> pd.DatetimeIndex:
    """Календарь разработки: sample_start <= дата < holdout_start. Отложенный период отсекается."""
    cal = pd.DatetimeIndex(pd.Index(dates)).normalize().unique().sort_values()
    return cal[(cal >= cfg.sample_start) & (cal < cfg.holdout_start)]


def walk_forward_folds(dates: Iterable[pd.Timestamp] | pd.Index, cfg: CVConfig) -> Iterator[Fold]:
    """Фолды: train = origins 0..e-h, purged = e-h+1..e-1, test = e..e+step-1, e = n0 + (k-1)*step.

    Дата цели каждого тестового origin строго раньше holdout_start; последний блок может быть короче step.
    """
    dev = dev_calendar(dates, cfg)
    h = cfg.horizon
    n_orig = len(dev) - h
    e, k = cfg.initial_train, 1
    while e < n_orig:
        stop = min(e + cfg.step, n_orig)
        yield Fold(k=k, horizon=h, train=dev[: e - h + 1], purged=dev[e - h + 1 : e],
                   test=dev[e:stop], target_end=dev[stop - 1 + h])
        e += cfg.step
        k += 1


def add_targets(panel: pd.DataFrame, horizons: Iterable[int] = (1, 5)) -> pd.DataFrame:
    """Добавляет y_rv_h{h} = mean(RV_{t+1..t+h}) и y_log_rv_h{h} = ln(y_rv_h{h}).

    Расчёт на общем календаре: отсутствующий день, неполный день (is_complete=False) или RV<=0
    внутри окна дают NaN. Значение на дату t не использует RV_t и данные позже t+h.
    """
    if list(panel.index.names) != ["date", "secid"]:
        raise ValueError("Ожидается индекс (date, secid)")
    dates = panel.index.get_level_values("date")
    secs = panel.index.get_level_values("secid")
    cal = pd.DatetimeIndex(dates.unique()).sort_values()
    rv = panel["rv"].where(panel["is_complete"].astype(bool)).where(panel["rv"] > 0)
    wide = rv.unstack("secid").reindex(cal)
    r = wide.index.get_indexer(dates)
    c = wide.columns.get_indexer(secs)
    out = panel.copy()
    for h in horizons:
        if h < 1:
            raise ValueError("горизонт должен быть >= 1")
        fwd = wide.rolling(h, min_periods=h).mean().shift(-h)
        y = fwd.to_numpy()[r, c]
        out[f"y_rv_h{h}"] = y
        out[f"y_log_rv_h{h}"] = np.log(y)
    return out
