"""Тесты rv_moex.models.baselines: интерфейс, HAR, GARCH, отсутствие утечки, перемешанные метки."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rv_moex import metrics as M
from rv_moex.models import baselines as B

FLOOR = 1e-12


def har_frame(rv: pd.Series, h: int = 1) -> pd.DataFrame:
    df = pd.DataFrame({"rv": rv})
    for k in (1, 5, 22):
        df[f"rv_{k}"] = rv.rolling(k).mean()
        df[f"log_rv_{k}"] = np.log(df[f"rv_{k}"])
    y = rv.rolling(h).mean().shift(-h)
    df[f"y_rv_h{h}"], df[f"y_log_rv_h{h}"] = y, np.log(y)
    return df


def ar_rv(n: int, phi: float = 0.97, sig: float = 0.3, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + sig * rng.standard_normal()
    return pd.Series(np.exp(np.log(1e-4) + x), index=pd.bdate_range("2023-01-02", periods=n))


def garch_frame(r: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"ret_day": r, "rv": r**2, "is_complete": True},
                        index=pd.bdate_range("2023-01-02", periods=len(r)))


def test_naive_uses_features_and_keeps_nan() -> None:
    df = har_frame(ar_rv(100), 5)
    df.loc[df.index[50], "rv_1"] = np.nan
    n1 = B.NaiveRV(5, "rv_1").fit(df).predict(df)
    n5 = B.NaiveRV(5, "rv_5").fit(df).predict(df)
    assert n1.equals(df["rv_1"].rename("naive_1")) and n5.equals(df["rv_5"].rename("naive_5"))
    assert np.isnan(n1.iloc[50])


def test_har_exact_recovery_and_prediction() -> None:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2023-01-02", periods=300)
    df = pd.DataFrame(rng.uniform(1e-5, 1e-3, (300, 3)), index=idx, columns=["rv_1", "rv_5", "rv_22"])
    df["y_rv_h1"] = 2e-6 + 0.3 * df["rv_1"] + 0.4 * df["rv_5"] + 0.2 * df["rv_22"]
    m = B.HAR(1).fit(df)
    assert m.coef_.to_numpy() == pytest.approx([2e-6, 0.3, 0.4, 0.2], rel=1e-6, abs=1e-9)
    assert m.predict(df).to_numpy() == pytest.approx(df["y_rv_h1"].to_numpy(), rel=1e-6)
    assert m.predict(df).index.equals(df.index)


def test_har_fit_ignores_nan_rows_and_requires_columns() -> None:
    df = har_frame(ar_rv(400, seed=1), 1)
    m = B.HAR(1).fit(df)
    assert m.n_ == int(np.isfinite(df[["rv_1", "rv_5", "rv_22", "y_rv_h1"]].to_numpy()).all(axis=1).sum())
    with pytest.raises(KeyError):
        B.HAR(1).fit(df.drop(columns=["rv_22"]))
    with pytest.raises(RuntimeError):
        B.HAR(1).predict(df)
    with pytest.raises(ValueError):
        B.HAR(1).fit(df.iloc[:40])


def test_har_fit_does_not_depend_on_test_rows() -> None:
    df = har_frame(ar_rv(600, seed=2), 1)
    tr, te = df.iloc[:400], df.iloc[400:]
    a = B.HAR(1, log=True).fit(tr)
    te2 = te.copy()
    te2[["y_rv_h1", "y_log_rv_h1"]] = 1.0
    b = B.HAR(1, log=True).fit(tr)
    assert a.coef_.equals(b.coef_) and a.predict(te).equals(b.predict(te2))


def test_log_har_bias_correction_reduces_bias() -> None:
    rng = np.random.default_rng(3)
    n = 20000
    idx = pd.bdate_range("2000-01-03", periods=n)
    x = rng.normal(-9.0, 1.0, n)
    df = pd.DataFrame({"log_rv_1": x, "log_rv_5": x, "log_rv_22": x}, index=idx)
    df["y_log_rv_h1"] = -1.0 + 0.9 * x + rng.normal(0.0, 0.8, n)
    df["y_rv_h1"] = np.exp(df["y_log_rv_h1"])
    tr, te = df.iloc[:10000], df.iloc[10000:]
    corr = B.HAR(1, log=True, bias_correction=True).fit(tr).predict(te)
    med = B.HAR(1, log=True, bias_correction=False).fit(tr).predict(te)
    ratio = lambda f: te["y_rv_h1"].mean() / f.mean()
    assert abs(ratio(corr) - 1) < abs(ratio(med) - 1) and abs(ratio(corr) - 1) < 0.05
    assert M.qlike(te["y_rv_h1"], corr, FLOOR) < M.qlike(te["y_rv_h1"], med, FLOOR)


def test_garch_filter_matches_loop() -> None:
    rng = np.random.default_rng(4)
    r = rng.normal(0, 1.0, 50)
    om, al, be, s0 = 0.05, 0.08, 0.9, 1.3
    got = B.garch_filter(r, om, al, be, s0)
    prev, ref = s0, []
    for x in r:
        prev = om + al * x * x + be * prev
        ref.append(prev)
    assert got == pytest.approx(ref, rel=1e-12)


def test_garch_recovers_parameters_and_forecast_quality(garch_sim) -> None:
    r, s2, _ = garch_sim(8000, seed=11)
    df = garch_frame(r)
    tr, te = df.iloc[:6000], df.iloc[6000:7999]
    m = B.GarchRV(1, backend="scipy").fit(tr)
    p = m.params_
    assert abs(p["alpha"] - 0.08) < 0.03 and abs(p["beta"] - 0.90) < 0.04
    f = m.predict(te)
    y_next = r[6001:8000] ** 2
    true_next = s2[6001:8000]
    assert np.corrcoef(f.to_numpy(), true_next)[0, 1] > 0.9
    assert M.qlike(y_next, f.to_numpy(), FLOOR) - M.qlike(y_next, true_next, FLOOR) < 0.02


def test_garch_h5_matches_closed_form_average(garch_sim) -> None:
    r, _, _ = garch_sim(3000, seed=12)
    df = garch_frame(r)
    tr, te = df.iloc[:2000], df.iloc[2000:]
    m1, m5 = B.GarchRV(1, backend="scipy").fit(tr), B.GarchRV(5, backend="scipy").fit(tr)
    f1, f5 = m1.predict(te), m5.predict(te)
    p = m1.params_
    pers, bar = p["alpha"] + p["beta"], p["omega"] / (1 - p["alpha"] - p["beta"]) / 1e4
    expected = np.mean([bar + pers ** j * (f1 - bar) for j in range(5)], axis=0)
    assert f5.to_numpy() == pytest.approx(expected, rel=1e-9)


def test_garch_no_lookahead_and_context_consistency(garch_sim) -> None:
    r, _, _ = garch_sim(2500, seed=13)
    df = garch_frame(r)
    tr, te = df.iloc[:1800], df.iloc[1800:]
    m = B.GarchRV(1, backend="scipy").fit(tr)
    base = m.predict(te)
    cut = 300
    bumped = te.copy()
    bumped.iloc[cut + 1 :, bumped.columns.get_loc("ret_day")] *= 5.0
    pd.testing.assert_series_equal(base.iloc[: cut + 1], m.predict(bumped).iloc[: cut + 1])
    ctx, te2 = df.iloc[1800:1804], df.iloc[1804:]
    pd.testing.assert_series_equal(m.predict(te2, context=ctx), base.iloc[4:])
    pd.testing.assert_series_equal(B.GarchRV(1, backend="scipy").fit(tr).predict(te), base)


def test_garch_calibration_scales_forecast(garch_sim) -> None:
    r, _, _ = garch_sim(3000, seed=14)
    df = garch_frame(r)
    tr, te = df.iloc[:2000], df.iloc[2000:]
    raw = B.GarchRV(1, backend="scipy").fit(tr)
    cal = B.GarchRV(1, calibrate=True, backend="scipy").fit(tr)
    assert 0.9 < cal.scale_ < 1.1 and raw.scale_ == 1.0
    assert cal.predict(te).to_numpy() == pytest.approx(cal.scale_ * raw.predict(te).to_numpy(), rel=1e-12)


def test_garch_skips_incomplete_days_and_errors(garch_sim) -> None:
    r, _, _ = garch_sim(1500, seed=15)
    df = garch_frame(r)
    df.loc[df.index[1200], "is_complete"] = False
    m = B.GarchRV(1, backend="scipy").fit(df.iloc[:1000])
    out = m.predict(df.iloc[1000:])
    assert np.isnan(out.iloc[200]) and out.drop(out.index[200]).notna().all()
    with pytest.raises(B.GarchFitError):
        B.GarchRV(1, backend="scipy").fit(df.iloc[:100])
    with pytest.raises(RuntimeError):
        B.GarchRV(1).predict(df)


def test_garch_arch_backend_agrees_with_scipy(garch_sim) -> None:
    pytest.importorskip("arch")
    r, _, _ = garch_sim(4000, seed=16)
    tr = garch_frame(r).iloc[:3000]
    a = B.GarchRV(1, backend="arch").fit(tr).params_
    s = B.GarchRV(1, backend="scipy").fit(tr).params_
    assert a["alpha"] == pytest.approx(s["alpha"], abs=0.01) and a["beta"] == pytest.approx(s["beta"], abs=0.01)
    assert a["omega"] == pytest.approx(s["omega"], rel=0.2)


def test_factory_names_and_independence() -> None:
    f1, f5 = B.default_baselines(1), B.default_baselines(5, sensitivity=True)
    assert set(f1) == {"naive_1", "har", "log_har", "log_har_median", "garch", "garch_cal"}
    assert {"naive_5", "garch_t"} <= set(f5)
    for k, make in f5.items():
        assert make() is not make() and make().name == k


@pytest.mark.parametrize("h", [1, 5])
def test_shuffled_labels_do_not_beat_naive(h: int) -> None:
    df = har_frame(ar_rv(2500, seed=21), h)
    tr, te = df.iloc[:1500], df.iloc[1500 : 2500 - h]
    y = te[f"y_rv_h{h}"]
    src = "rv_1" if h == 1 else "rv_5"
    naive = B.NaiveRV(h, src).predict(te)
    good = B.HAR(h).fit(tr).predict(te)
    rng = np.random.default_rng(5)
    shuf = tr.copy()
    perm = rng.permutation(len(shuf))
    shuf[f"y_rv_h{h}"] = shuf[f"y_rv_h{h}"].to_numpy()[perm]
    bad = B.HAR(h).fit(shuf).predict(te)
    floor = M.floor_from_train(tr["rv"])
    q = lambda f: M.qlike(y, f, floor)
    assert q(bad) > q(naive) and q(bad) > q(good)
    l_naive, l_bad = M.qlike_loss(y, naive, floor).to_numpy(), M.qlike_loss(y, bad, floor).to_numpy()
    res = M.dm_test(l_naive, l_bad, h, alternative="greater")
    assert M.dm_test(l_naive, l_bad, h).sign == -1 and res.pvalue > 0.5
