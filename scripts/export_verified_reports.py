"""Export verified crowdsourced spot reports as ML ground-truth labels.

Converts high-trust community spot reports (GPS-verified or peer-confirmed)
into binary availability labels (``open -> 1.0``, ``taken/blocked/sweeping -> 0.0``)
so they can feed calibration and retraining pipelines without synthetic data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sf_parking.database import connect

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "data" / "verified_spot_labels.jsonl"


def status_to_availability_label(status: str) -> float:
    """Map a crowdsourced spot status to a binary availability label."""
    return 1.0 if status.strip().lower() == "open" else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--min-confirmations", type=int, default=0)
    parser.add_argument("--require-gps-or-confirmation", action="store_true", default=True)
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args(argv)

    conn = connect(args.database_url)
    try:
        rows = conn.run(
            """
            SELECT report_id, post_id, latitude, longitude, status,
                   reported_at, gps_verified, confirmations_count
            FROM spot_reports
            WHERE confirmations_count >= :min_conf
              AND (NOT :req_trust OR gps_verified = true OR confirmations_count >= 1)
            ORDER BY reported_at ASC
            """,
            min_conf=args.min_confirmations,
            req_trust=args.require_gps_or_confirmation,
        )
    finally:
        conn.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for r in rows:
            record = {
                "report_id": int(r[0]),
                "post_id": r[1],
                "latitude": float(r[2]),
                "longitude": float(r[3]),
                "status": r[4],
                "availability_label": status_to_availability_label(r[4]),
                "reported_at": r[5].isoformat(),
                "gps_verified": bool(r[6]),
                "confirmations_count": int(r[7]),
            }
            handle.write(json.dumps(record) + "\n")

    print(f"Exported {len(rows):,} verified spot labels to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
