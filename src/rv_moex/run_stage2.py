"""Стадия 2: все ориентиры на одних фолдах, таблицы QLIKE / MSE(log RV) и тесты Диболда–Мариано.

Запуск (PowerShell, из корня репозитория):
    python -m rv_moex.run_stage2 --panel data/processed/panel.parquet --out-dir reports
Выход: reports/stage2_baselines.csv, reports/stage2_dm.csv, reports/stage2_folds.csv,
       data/processed/stage2_forecasts.parquet (прогнозы по фолдам; data/ не попадает в git).
Отложенный период недоступен: фолды строятся по календарю до cfg.holdout_start (см. cv.py).
"""
from __future__ import annotations

import argparse
import logging
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from rv_moex import metrics as M
from rv_moex.cv import HOLDOUT_START, SAMPLE_START, CVConfig, add_targets, walk_forward_folds
from rv_moex.models.baselines import GarchFitError, default_baselines

log = logging.getLogger(__name__)
MEAN = "MEAN"
LOSSES = {"qlike": "ql", "mse_log": "ms"}


def load_panel(path: Path | str) -> pd.DataFrame:
    """Читает панель признаков; индекс (date, secid)."""
    df = pd.read_parquet(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df.set_index(["date", "secid"])
    if list(df.index.names) != ["date", "secid"]:
        raise ValueError("Ожидается индекс (date, secid)")
    return df.sort_index()


def collect_forecasts(panel: pd.DataFrame, cfg: CVConfig, *, backend: str = "arch", sensitivity: bool = False,
                      secids: Sequence[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Прогнозы всех ориентиров на фолдах cfg. Возвращает (прогнозы в широком формате, таблица фолдов)."""
    h = cfg.horizon
    panel = add_targets(panel, (h,))
    folds = list(walk_forward_folds(panel.index.get_level_values("date"), cfg))
    if not folds:
        raise ValueError("Нет ни одного фолда: проверьте initial_train и границы периода")
    factories = default_baselines(h, backend=backend, sensitivity=sensitivity)  # type: ignore[arg-type]
    blocks: list[pd.DataFrame] = []
    ids = list(secids) if secids else sorted(panel.index.get_level_values("secid").unique())
    for secid in ids:
        df = panel.xs(secid, level="secid").sort_index()
        for fold in folds:
            tr, te, ctx = (df[df.index.isin(ix)] for ix in (fold.train, fold.test, fold.purged))
            if te.empty:
                continue
            try:
                floor = M.floor_from_train(tr["rv"].where(tr["is_complete"].astype(bool)))
            except ValueError:
                log.warning("%s, фолд %d: нет положительных RV в обучении, фолд пропущен", secid, fold.k)
                continue
            block = pd.DataFrame({"horizon": h, "fold": fold.k, "secid": secid, "date": te.index,
                                  "y": te[f"y_rv_h{h}"].to_numpy(), "floor": floor}, index=te.index)
            for name, make in factories.items():
                try:
                    block[name] = make().fit(tr).predict(te, ctx).reindex(te.index)
                except (GarchFitError, ValueError) as exc:
                    log.warning("%s, фолд %d, %s: %s", secid, fold.k, name, exc)
                    block[name] = np.nan
            blocks.append(block.reset_index(drop=True))
    fc = pd.concat(blocks, ignore_index=True)
    ft = pd.DataFrame([{"horizon": h, "fold": f.k, "train_start": f.train_start, "train_end": f.train_end,
                        "n_purged": len(f.purged), "test_start": f.test_start, "test_end": f.test_end,
                        "n_test": len(f.test), "target_end": f.target_end} for f in folds])
    if fc["date"].max() >= cfg.holdout_start:
        raise RuntimeError("Прогнозы затрагивают отложенный период")
    return fc, ft


def evaluate(fc: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Потери на общем наборе точек: y > 0 и конечные прогнозы всех моделей. Колонки ql_*, ms_*, fl_*."""
    ok = np.isfinite(fc["y"]) & (fc["y"] > 0) & np.isfinite(fc[list(models)]).all(axis=1)
    c = fc[ok].sort_values(["secid", "date"]).reset_index(drop=True)
    y = c["y"].to_numpy()
    out = {f"{p}_{m}": np.full(len(c), np.nan) for m in models for p in ("ql", "ms")}
    for _, pos in c.groupby(["secid", "fold"]).indices.items():
        floor = float(c["floor"].iloc[pos[0]])
        for m in models:
            yh = c[m].to_numpy()[pos]
            out[f"ql_{m}"][pos] = M.qlike_loss(y[pos], yh, floor)
            out[f"ms_{m}"][pos] = M.mse_log_loss(y[pos], yh, floor)
    fl = {f"fl_{m}": (c[m].to_numpy() <= c["floor"].to_numpy()) for m in models}
    return pd.concat([c, pd.DataFrame(out), pd.DataFrame(fl)], axis=1)


def summarize(c: pd.DataFrame, models: Sequence[str], h: int) -> pd.DataFrame:
    """Средние потери по тикерам и в среднем (строка MEAN — среднее по тикерам с равными весами)."""
    rows = []
    for m in models:
        per = c.groupby("secid").agg(n_obs=("y", "size"), qlike=(f"ql_{m}", "mean"), mse_log=(f"ms_{m}", "mean"),
                                     n_floored=(f"fl_{m}", "sum"))
        mean = pd.DataFrame({"n_obs": [per["n_obs"].sum()], "qlike": [per["qlike"].mean()],
                             "mse_log": [per["mse_log"].mean()], "n_floored": [per["n_floored"].sum()]}, index=[MEAN])
        t = pd.concat([per, mean])
        t.insert(0, "model", m)
        t.insert(0, "horizon", h)
        rows.append(t.rename_axis("secid").reset_index())
    return pd.concat(rows, ignore_index=True)


def dm_table(c: pd.DataFrame, models: Sequence[str], h: int, reference: str,
             winsor: float | None = 0.01) -> pd.DataFrame:
    """DM-тест каждой модели против reference: по тикерам и по кросс-секционному среднему (PANEL)."""
    rows = []

    def add(res: M.DMResult, loss: str, m: str, scope: str, w: float | None) -> None:
        rows.append({"horizon": h, "loss": loss, "model": m, "reference": reference, "scope": scope,
                     "winsorize": w, "n": res.n, "mean_diff": res.mean_diff, "stat": res.stat,
                     "pvalue": res.pvalue, "sign": res.sign})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for loss, p in LOSSES.items():
            for m in (x for x in models if x != reference):
                for w in (None, winsor) if winsor else (None,):
                    for secid, g in c.groupby("secid"):
                        add(M.dm_test(g[f"{p}_{m}"].to_numpy(), g[f"{p}_{reference}"].to_numpy(), h, winsorize=w),
                            loss, m, str(secid), w)
                    a = c.pivot(index="date", columns="secid", values=f"{p}_{m}")
                    b = c.pivot(index="date", columns="secid", values=f"{p}_{reference}")
                    add(M.dm_panel(a, b, h, winsorize=w), loss, m, "PANEL", w)
    return pd.DataFrame(rows)


def run(panel_path: Path | str, out_dir: Path | str, forecasts_path: Path | str, *, horizons: Sequence[int] = (1, 5),
        initial_train: int = 504, step: int = 21, backend: str = "arch", sensitivity: bool = False,
        secids: Sequence[str] | None = None, sample_start: pd.Timestamp = SAMPLE_START,
        holdout_start: pd.Timestamp = HOLDOUT_START, reference: str = "naive_1") -> dict[str, pd.DataFrame]:
    """Полный прогон стадии 2; возвращает таблицы и записывает их на диск."""
    panel = load_panel(panel_path)
    summ, dms, folds_all, fcs = [], [], [], []
    for h in horizons:
        cfg = CVConfig(horizon=h, initial_train=initial_train, step=step, sample_start=sample_start,
                       holdout_start=holdout_start)
        fc, ft = collect_forecasts(panel, cfg, backend=backend, sensitivity=sensitivity, secids=secids)
        models = [m for m in fc.columns if m not in {"horizon", "fold", "secid", "date", "y", "floor"}]
        c = evaluate(fc, models)
        log.info("h=%d: прогнозов %d, общий набор %d (%.1f%%)", h, len(fc), len(c), 100 * len(c) / max(len(fc), 1))
        summ.append(summarize(c, models, h))
        dms.append(dm_table(c, models, h, reference))
        folds_all.append(ft)
        fcs.append(fc)
    out = {"baselines": pd.concat(summ, ignore_index=True), "dm": pd.concat(dms, ignore_index=True),
           "folds": pd.concat(folds_all, ignore_index=True), "forecasts": pd.concat(fcs, ignore_index=True)}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out["baselines"].to_csv(out_dir / "stage2_baselines.csv", index=False)
    out["dm"].to_csv(out_dir / "stage2_dm.csv", index=False)
    out["folds"].to_csv(out_dir / "stage2_folds.csv", index=False)
    Path(forecasts_path).parent.mkdir(parents=True, exist_ok=True)
    out["forecasts"].to_parquet(forecasts_path, index=False, engine="pyarrow")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Стадия 2: ориентиры на walk-forward-фолдах")
    ap.add_argument("--panel", type=Path, default=Path("data/processed/panel.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("reports"))
    ap.add_argument("--forecasts", type=Path, default=Path("data/processed/stage2_forecasts.parquet"))
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--initial-train", type=int, default=504)
    ap.add_argument("--step", type=int, default=21)
    ap.add_argument("--backend", choices=["arch", "scipy"], default="arch")
    ap.add_argument("--sensitivity", action="store_true", help="добавить GARCH со Стьюдентом")
    ap.add_argument("--secids", nargs="+", default=None)
    ap.add_argument("--reference", default="naive_1")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    res = run(args.panel, args.out_dir, args.forecasts, horizons=args.horizons, initial_train=args.initial_train,
              step=args.step, backend=args.backend, sensitivity=args.sensitivity, secids=args.secids,
              reference=args.reference)
    pd.options.display.float_format = "{:.4f}".format
    for h in args.horizons:
        t = res["baselines"].query("horizon == @h")
        for col in ("qlike", "mse_log"):
            print(f"\nh={h}: {col}")
            print(t.pivot(index="model", columns="secid", values=col).sort_values(MEAN).to_string())
        print(f"\nh={h}: срезано прогнозов (MEAN-строка) / наблюдений")
        print(t[t.secid == MEAN].set_index("model")[["n_obs", "n_floored"]].to_string())
    print(f"\nЗаписано: {args.out_dir / 'stage2_baselines.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
