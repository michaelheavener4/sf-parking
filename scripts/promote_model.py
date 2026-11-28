"""Evaluate ML tournament reports against promotion gates (docs/ML_SYSTEM.md).

Reads tournament JSON reports from ``models/`` and checks whether any candidate
clears the promotion gates:
1. Finite aggregate MAE/RMSE.
2. Aggregate MAE improves over (or does not regress vs) persistence.
3. Transition regime (|Δ| >= 0.10) MAE improves over persistence when present.

With ``--apply``, writes the winning decision to ``models/active_model.json``.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
DEFAULT_REPORTS = (
    "paid_state_spatial_tournament.json",
    "paid_state_change_tournament.json",
    "paid_state_event_tournament.json",
)


def _extract_mae_pair(report: dict[str, Any]) -> tuple[str, float, float] | None:
    """Return (candidate_name, candidate_mae, persistence_mae) from a tournament report."""
    # Format 1: train_event_driven.py
    if "event_driven_expected_state" in report and "persistence" in report:
        return (
            str(report.get("model", "event_driven")),
            float(report["event_driven_expected_state"]["mae"]),
            float(report["persistence"]["mae"]),
        )
    # Format 2: train_state_change.py
    results = report.get("results")
    if isinstance(results, dict) and "persistence" in results:
        persist_mae = float(results["persistence"]["mae"])
        for key, vals in results.items():
            if key != "persistence" and isinstance(vals, dict) and "mae" in vals:
                return (str(report.get("model", key)), float(vals["mae"]), persist_mae)
    # Format 3: train_spatial_paid_state.py (models dict)
    models = report.get("models")
    if isinstance(models, dict) and "persistence" in models:
        persist_mae = float(models["persistence"]["overall"]["mae"])
        best: tuple[str, float, float] | None = None
        for key, vals in models.items():
            if key == "persistence" or not isinstance(vals, dict):
                continue
            overall = vals.get("overall")
            if isinstance(overall, dict) and "mae" in overall:
                cand_mae = float(overall["mae"])
                if best is None or cand_mae < best[1]:
                    best = (key, cand_mae, persist_mae)
        return best
    return None


def _extract_transition_maes(report: dict[str, Any]) -> tuple[float | None, float | None]:
    """Return (candidate_transition_mae, persistence_transition_mae) for |Δ|>=0.10."""
    transitions = report.get("transitions")
    if isinstance(transitions, dict):
        bucket = transitions.get("0.1") or transitions.get("0.10")
        if isinstance(bucket, dict):
            if "state_change" in bucket and "persistence" in bucket:
                return bucket["state_change"].get("mae"), bucket["persistence"].get("mae")
            if "mae" in bucket:
                return bucket.get("mae"), None
    return None, None


def evaluate_candidate_report(report: dict[str, Any]) -> dict[str, Any]:
    """Check one tournament report against ML_SYSTEM.md promotion gates."""
    pair = _extract_mae_pair(report)
    if pair is None:
        return {
            "eligible": False,
            "reason": "unrecognized tournament report format",
        }
    model_name, cand_mae, persist_mae = pair
    if not (math.isfinite(cand_mae) and math.isfinite(persist_mae)):
        return {
            "model": model_name,
            "eligible": False,
            "reason": "non-finite MAE metric",
        }

    mae_gain = persist_mae - cand_mae
    if mae_gain <= 0:
        return {
            "model": model_name,
            "eligible": False,
            "candidate_mae": cand_mae,
            "persistence_mae": persist_mae,
            "mae_gain": mae_gain,
            "reason": "aggregate MAE does not beat persistence",
        }

    trans_cand, trans_persist = _extract_transition_maes(report)
    if (
        trans_cand is not None
        and trans_persist is not None
        and float(trans_cand) >= float(trans_persist)
    ):
        return {
            "model": model_name,
            "eligible": False,
            "candidate_mae": cand_mae,
            "persistence_mae": persist_mae,
            "mae_gain": mae_gain,
            "transition_mae": float(trans_cand),
            "persistence_transition_mae": float(trans_persist),
            "reason": "transition regime |Δ|>=0.10 MAE does not beat persistence",
        }

    return {
        "model": model_name,
        "eligible": True,
        "candidate_mae": cand_mae,
        "persistence_mae": persist_mae,
        "mae_gain": mae_gain,
        "transition_mae": float(trans_cand) if trans_cand is not None else None,
        "reason": "cleared promotion gates",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the winning candidate to models/active_model.json",
    )
    args = parser.parse_args(argv)

    evaluations = []
    for name in DEFAULT_REPORTS:
        path = args.models_dir / name
        if not path.exists():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        ev = evaluate_candidate_report(report)
        ev["report"] = name
        evaluations.append(ev)

    eligible = [e for e in evaluations if e.get("eligible")]
    winner = max(eligible, key=lambda e: e["mae_gain"]) if eligible else None

    summary = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "candidates": evaluations,
        "winner": winner,
    }
    print(json.dumps(summary, indent=2))

    if args.apply and winner is not None:
        args.models_dir.mkdir(parents=True, exist_ok=True)
        active_path = args.models_dir / "active_model.json"
        active_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Promoted {winner['model']} → {active_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
