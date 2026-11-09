"""Тесты rv_moex.run_stage2: общий набор точек, отсутствие доступа к отложенному периоду, согласованность таблиц."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rv_moex import run_stage2 as R
from rv_moex.cv import CVConfig


def make_panel(simulate, n: int = 700, tickers=("AAA", "BBB"), drop: dict | None = None) -> pd.DataFrame:
    days = pd.bdate_range("2023-01-02", periods=n)
    frames = []
    for i, t in enumerate(tickers):
        r, _, _ = simulate(n, seed=100 + i)
        df = pd.DataFrame({"ret_day": r, "rv": r**2 + 1e-8, "is_complete": True}, index=days)
        for k in (1, 5, 22):
            df[f"rv_{k}"] = df["rv"].rolling(k).mean()
            df[f"log_rv_{k}"] = np.log(df[f"rv_{k}"])
        df.index.name = "date"
        df["secid"] = t
        frames.append(df.reset_index())
    p = pd.concat(frames).set_index(["date", "secid"]).sort_index()
    for secid, (a, b) in (drop or {}).items():
        idx = [(d, secid) for d in days[a:b]]
        p = p.drop(index=idx)
    return p


@pytest.fixture(scope="module")
def panel(garch_sim) -> pd.DataFrame:
    return make_panel(garch_sim)


def _run(panel: pd.DataFrame, tmp_path, holdout: pd.Timestamp, **kw):
    path = tmp_path / "panel.parquet"
    panel.reset_index().to_parquet(path, index=False)
    return R.run(path, tmp_path / "rep", tmp_path / "fc.parquet", horizons=kw.pop("horizons", (1,)),
                 initial_train=250, step=63, backend="scipy", holdout_start=holdout, **kw)


def test_run_outputs_and_common_sample(panel, tmp_path) -> None:
    days = panel.index.get_level_values("date").unique()
    holdout = days[600]
    res = _run(panel, tmp_path, holdout, horizons=(1, 5))
    for f in ("stage2_baselines.csv", "stage2_dm.csv", "stage2_folds.csv"):
        assert (tmp_path / "rep" / f).exists()
    assert (tmp_path / "fc.parquet").exists()
    b = res["baselines"]
    assert set(b["horizon"]) == {1, 5} and {"MEAN", "AAA", "BBB"} <= set(b["secid"])
    assert {"naive_1", "har", "log_har", "log_har_median", "garch", "garch_cal"} <= set(b["model"])
    assert "naive_5" in set(b.query("horizon == 5")["model"]) and "naive_5" not in set(b.query("horizon == 1")["model"])
    for (h, secid), g in b.groupby(["horizon", "secid"]):
        assert g["n_obs"].nunique() == 1, (h, secid)
    assert np.isfinite(b[["qlike", "mse_log"]].to_numpy()).all()
    mean = b[b.secid == "MEAN"].set_index(["horizon", "model"])
    per = b[b.secid != "MEAN"].groupby(["horizon", "model"])["qlike"].mean()
    assert mean["qlike"].to_numpy() == pytest.approx(per.loc[mean.index].to_numpy())


def test_holdout_is_never_used(panel, tmp_path) -> None:
    days = panel.index.get_level_values("date").unique()
    holdout = days[600]
    (tmp_path / "a").mkdir()
    a = _run(panel, tmp_path / "a", holdout)
    changed = panel.copy()
    late = changed.index.get_level_values("date") >= holdout
    changed.loc[late, ["rv", "ret_day", "rv_1", "rv_5", "rv_22", "log_rv_1", "log_rv_5", "log_rv_22"]] *= 7.0
    (tmp_path / "b").mkdir()
    b = _run(changed, tmp_path / "b", holdout)
    assert a["forecasts"]["date"].max() < holdout
    pd.testing.assert_frame_equal(a["baselines"], b["baselines"])
    pd.testing.assert_frame_equal(a["forecasts"], b["forecasts"])


def test_missing_days_reduce_common_sample(garch_sim, tmp_path) -> None:
    p = make_panel(garch_sim, drop={"BBB": (330, 350)})
    holdout = p.index.get_level_values("date").unique()[600]
    res = _run(p, tmp_path, holdout)
    n = res["baselines"].query("model == 'har' and secid != 'MEAN'").set_index("secid")["n_obs"]
    assert n["BBB"] < n["AAA"]


def test_dm_table_structure_and_reference(panel, tmp_path) -> None:
    holdout = panel.index.get_level_values("date").unique()[600]
    res = _run(panel, tmp_path, holdout)
    dm = res["dm"]
    assert "naive_1" not in set(dm["model"]) and set(dm["reference"]) == {"naive_1"}
    assert {"AAA", "BBB", "PANEL"} == set(dm["scope"]) and set(dm["loss"]) == {"qlike", "mse_log"}
    assert dm["winsorize"].isna().any() and (dm["winsorize"] == 0.01).any()
    assert dm.query("scope == 'PANEL'")["pvalue"].between(0, 1).all()
    b = res["baselines"].query("secid == 'MEAN'").set_index("model")["qlike"]
    sign = dm.query("scope == 'PANEL' and loss == 'qlike' and model == 'garch' and winsorize != winsorize")["sign"].iloc[0]
    assert sign == int(np.sign(b["garch"] - b["naive_1"]))


def test_garch_beats_noisy_naive_on_garch_data(panel, tmp_path) -> None:
    holdout = panel.index.get_level_values("date").unique()[600]
    b = _run(panel, tmp_path, holdout)["baselines"].query("secid == 'MEAN'").set_index("model")
    assert b.loc["garch", "qlike"] < b.loc["naive_1", "qlike"]
    assert b.loc["garch", "mse_log"] < b.loc["naive_1", "mse_log"]


def test_no_folds_raises(panel) -> None:
    with pytest.raises(ValueError):
        R.collect_forecasts(panel, CVConfig(horizon=1, initial_train=5000, holdout_start=pd.Timestamp("2026-05-01")),
                            backend="scipy")
