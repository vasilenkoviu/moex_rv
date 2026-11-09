"""Тесты rv_moex.cv: геометрия фолдов, purging, отложенный период, цели без заглядывания вперёд."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rv_moex.cv import CVConfig, Fold, add_targets, dev_calendar, walk_forward_folds

CAL = pd.bdate_range("2023-01-02", "2026-11-02")


def cfg(h: int = 1, n0: int = 504, step: int = 21) -> CVConfig:
    return CVConfig(horizon=h, initial_train=n0, step=step)


@pytest.mark.parametrize("h", [1, 5])
def test_folds_geometry_and_no_overlap(h: int) -> None:
    c = cfg(h)
    folds = list(walk_forward_folds(CAL, c))
    pos = {d: i for i, d in enumerate(dev_calendar(CAL, c))}
    assert len(folds) > 10
    prev_end = -1
    for i, f in enumerate(folds):
        e = pos[f.test_start]
        assert e == c.initial_train + i * c.step
        assert pos[f.train_start] == 0 and pos[f.train_end] == e - h
        assert len(f.purged) == h - 1
        assert pos[f.train_end] + h <= e
        assert set(f.train).isdisjoint(f.test) and set(f.purged).isdisjoint(f.test)
        assert set(f.purged).isdisjoint(f.train)
        assert pos[f.test_start] > prev_end
        prev_end = pos[f.test_end]
    all_test = np.concatenate([f.test.to_numpy() for f in folds])
    assert len(all_test) == len(set(all_test))
    assert pd.DatetimeIndex(all_test).is_monotonic_increasing


def test_expanding_window_grows_by_step() -> None:
    folds = list(walk_forward_folds(CAL, cfg(5)))
    sizes = [len(f.train) for f in folds]
    assert all(b - a == 21 for a, b in zip(sizes, sizes[1:]))
    assert len({f.train_start for f in folds}) == 1


@pytest.mark.parametrize("h", [1, 5])
def test_holdout_is_unreachable(h: int) -> None:
    c = cfg(h)
    for f in walk_forward_folds(CAL, c):
        used = f.train.append(f.purged).append(f.test)
        assert used.max() < c.holdout_start
        assert f.target_end < c.holdout_start
    last = list(walk_forward_folds(CAL, c))[-1]
    dev = dev_calendar(CAL, c)
    assert last.target_end == dev[-1]
    assert last.test_end == dev[-1 - h]


def test_holdout_data_do_not_change_folds() -> None:
    c = cfg(5)
    a = list(walk_forward_folds(CAL, c))
    b = list(walk_forward_folds(CAL[CAL < c.holdout_start], c))
    assert [str(f) for f in a] == [str(f) for f in b]


def test_sample_start_excludes_warmup() -> None:
    cal = pd.bdate_range("2022-11-01", "2026-11-02")
    f0 = next(walk_forward_folds(cal, cfg()))
    assert f0.train_start >= pd.Timestamp("2023-01-01")


def test_masks_multiindex() -> None:
    idx = pd.MultiIndex.from_product([CAL, ["A", "B"]], names=["date", "secid"])
    f = next(walk_forward_folds(CAL, cfg(5)))
    tr, te = f.masks(idx)
    assert tr.sum() == 2 * len(f.train) and te.sum() == 2 * len(f.test)
    assert not (tr & te).any()


def test_bad_config() -> None:
    with pytest.raises(ValueError):
        CVConfig(horizon=0)
    with pytest.raises(ValueError):
        CVConfig(horizon=5, initial_train=5)


def _panel(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-08", periods=n)
    idx = pd.MultiIndex.from_product([days, ["A", "B"]], names=["date", "secid"])
    return pd.DataFrame({"rv": rng.uniform(1e-5, 1e-3, len(idx)), "is_complete": True}, index=idx)


def test_targets_match_manual_computation() -> None:
    p = add_targets(_panel(), (1, 5))
    rv = p["rv"].xs("A", level="secid").to_numpy()
    y1 = p["y_rv_h1"].xs("A", level="secid").to_numpy()
    y5 = p["y_rv_h5"].xs("A", level="secid").to_numpy()
    assert y1[:-1] == pytest.approx(rv[1:])
    assert y5[10] == pytest.approx(rv[11:16].mean())
    assert np.isnan(y1[-1]) and np.isnan(y5[-5:]).all() and not np.isnan(y5[-6])
    assert p["y_log_rv_h5"].dropna().to_numpy() == pytest.approx(np.log(p["y_rv_h5"].dropna().to_numpy()))


def test_targets_nan_for_incomplete_and_missing_days() -> None:
    p = _panel()
    days = p.index.get_level_values("date").unique()
    p.loc[(days[20], "A"), "is_complete"] = False
    p = p.drop(index=[(days[30], "B")])
    q = add_targets(p, (1, 5))
    ya = q["y_rv_h5"].xs("A", level="secid")
    assert ya.iloc[15:20].isna().all() and not np.isnan(ya.iloc[14]) and not np.isnan(ya.iloc[20])
    yb = q["y_rv_h1"].xs("B", level="secid")
    assert np.isnan(yb.loc[days[29]]) and not np.isnan(q["y_rv_h1"].xs("A", level="secid").loc[days[29]])


def test_target_has_no_lookahead_beyond_horizon_and_excludes_today() -> None:
    p = _panel()
    days = p.index.get_level_values("date").unique()
    t, h = 25, 5
    base = add_targets(p, (h,))["y_rv_h5"]
    far = p.copy()
    far.loc[far.index.get_level_values("date") > days[t + h], "rv"] = 1e3
    assert add_targets(far, (h,))["y_rv_h5"].loc[days[: t + 1]].equals(base.loc[days[: t + 1]])
    today = p.copy()
    today.loc[today.index.get_level_values("date") == days[t], "rv"] = 1e3
    assert add_targets(today, (h,))["y_rv_h5"].loc[days[t]].equals(base.loc[days[t]])
