"""Train and evaluate a leakage-safe model of hourly availability change."""

from __future__ import annotations

import argparse
import json
import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from sf_parking.database import connect
from sf_parking.ml_features import (
    FEATURES_SPATIAL,
    SpatialFeatureConfig,
    build_spatial_features,
)

# Support both `python -m scripts.train_state_change` and the normal
# executable form `python scripts/train_state_change.py`.
try:
    from scripts.benchmark_paid_state_lgbm import sample_day_targets
except ModuleNotFoundError as exc:
    if exc.name != "scripts":
        raise
    from benchmark_paid_state_lgbm import sample_day_targets

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "paid_state_change_tournament.json"


def collect(conn, start, end, per_day, seed):
    rows = []
    day = start
    while day <= end:
        part = sample_day_targets(conn, day, per_day, seed)
        rows.extend(part)
        print(f"  {day}: +{len(part):,} targets; total={len(rows):,}", flush=True)
        day += timedelta(days=1)
    return rows


def features(conn, targets, cfg, batch):
    frames = []
    for i in range(0, len(targets), batch):
        frame = build_spatial_features(conn, targets[i : i + batch], config=cfg)
        if not frame.empty:
            frames.append(frame)
        print(f"  features {min(i + batch, len(targets)):,}/{len(targets):,}", flush=True)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fit(train, val):
    import lightgbm as lgb

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.05,
        reg_lambda=0.2,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        train[FEATURES_SPATIAL],
        train.delta,
        eval_set=[(val[FEATURES_SPATIAL], val.delta)],
        callbacks=[lgb.early_stopping(75, verbose=False)],
    )
    return model


def metric(y, p):
    err = p - y
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "bias": float(np.mean(err)),
    }


def transition(y, lag, p, threshold):
    delta = y - lag
    mask = np.abs(delta) >= (threshold - 1e-12)
    if not mask.any():
        return {"n": 0, "mae": None, "direction_accuracy": None, "mean_abs_delta": None}
    pred_delta = p - lag
    return {
        "n": int(mask.sum()),
        "mae": float(np.mean(np.abs(p[mask] - y[mask]))),
        "direction_accuracy": float(np.mean((delta[mask] > 0) == (pred_delta[mask] > 0))),
        "mean_abs_delta": float(np.mean(np.abs(delta[mask]))),
    }


def choose_windows(first, latest, train_days, val_days, test_days):
    first_day, last_day = first.date(), latest.date()
    avail = (last_day - first_day).days + 1
    td = min(test_days, max(1, avail // 4))
    vd = min(val_days, max(1, avail // 4))
    tr = min(train_days, avail - td - vd)
    test_start = last_day - timedelta(days=td - 1)
    val_start = test_start - timedelta(days=vd)
    train_start = max(first_day, val_start - timedelta(days=tr))
    train_end = val_start - timedelta(days=1)
    return train_start, train_end, val_start, test_start, last_day


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-days", type=int, default=90)
    ap.add_argument("--validation-days", type=int, default=7)
    ap.add_argument("--test-days", type=int, default=7)
    ap.add_argument("--max-train-rows", type=int, default=250000)
    ap.add_argument("--max-validation-rows", type=int, default=100000)
    ap.add_argument("--max-test-rows", type=int, default=150000)
    ap.add_argument("--neighbor-k", type=int, default=24)
    ap.add_argument("--neighbor-radius-m", type=float, default=250)
    ap.add_argument("--feature-batch-size", type=int, default=10000)
    ap.add_argument("--transition-threshold", type=float, default=0.10)
    args = ap.parse_args()

    print("🔬 SF PARKING — STATE-CHANGE TOURNAMENT")
    conn = connect()
    try:
        first, latest = conn.run(
            "SELECT min(slot_start), max(slot_start) "
            "FROM parking_state_hourly WHERE slot_start <= NOW()"
        )[0]
        tr0, tr1, v0, t0, t1 = choose_windows(
            first, latest, args.train_days, args.validation_days, args.test_days
        )
        print(
            f"Train {tr0} → {tr1}; "
            f"Validation {v0} → {t0 - timedelta(days=1)}; "
            f"Test {t0} → {t1}"
        )
        train = collect(
            conn,
            tr0,
            tr1,
            math.ceil(args.max_train_rows / max(1, (tr1 - tr0).days + 1)),
            51,
        )[: args.max_train_rows]
        val = collect(
            conn,
            v0,
            t0 - timedelta(days=1),
            math.ceil(args.max_validation_rows / max(1, (t0 - v0).days)),
            52,
        )[: args.max_validation_rows]
        test = collect(
            conn,
            t0,
            t1,
            math.ceil(args.max_test_rows / max(1, (t1 - t0).days + 1)),
            53,
        )[: args.max_test_rows]

        cfg = SpatialFeatureConfig(args.neighbor_k, args.neighbor_radius_m)
        print("[1/3] Features")
        tr = features(conn, train, cfg, args.feature_batch_size)
        va = features(conn, val, cfg, args.feature_batch_size)
        te = features(conn, test, cfg, args.feature_batch_size)
    finally:
        conn.close()

    for df in (tr, va, te):
        df["delta"] = df.target - df.lag1_availability

    print("[2/3] Training delta model")
    model = fit(tr, va)
    pred_delta = np.asarray(model.predict(te[FEATURES_SPATIAL]), float)
    lag = te.lag1_availability.to_numpy(float)
    y = te.target.to_numpy(float)
    state_pred = np.clip(lag + pred_delta, 0, 1)
    persistence = lag

    results = {
        "persistence": metric(y, persistence),
        "state_change_reconstructed": metric(y, state_pred),
    }
    thresholds = {
        str(t): {
            "persistence": transition(y, lag, persistence, t),
            "state_change": transition(y, lag, state_pred, t),
        }
        for t in (0.05, 0.10, 0.15, 0.25)
    }

    print("[3/3] Results")
    for name, vals in results.items():
        print(
            f"{name}: MAE={vals['mae']:.6f} "
            f"RMSE={vals['rmse']:.6f} bias={vals['bias']:.6f}"
        )
    for t, vals in thresholds.items():
        sc = vals["state_change"]
        print(f"|Δ|>={t}: n={sc['n']} MAE={sc['mae']} direction={sc['direction_accuracy']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "version": 1,
                "windows": {
                    "train": [str(tr0), str(tr1)],
                    "validation": [str(v0), str(t0 - timedelta(days=1))],
                    "test": [str(t0), str(t1)],
                },
                "results": results,
                "transitions": thresholds,
                "feature_count": len(FEATURES_SPATIAL),
                "model": "spatial_dynamic_delta_v1",
            },
            indent=2,
            default=str,
        )
    )
    print(f"Report: {OUT}")


if __name__ == "__main__":
    main()
