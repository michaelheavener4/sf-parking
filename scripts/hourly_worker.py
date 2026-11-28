"""Container-friendly periodic worker for the hourly forecast pipeline.

Runs ``scripts/run_hourly_forecast.py`` on a fixed interval (default 3600s)
with graceful SIGTERM/SIGINT shutdown so it can run alongside the API in
``docker-compose.prod.yml``.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FORECAST_SCRIPT = REPO_ROOT / "scripts" / "run_hourly_forecast.py"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=int(os.environ.get("FORECAST_INTERVAL_SECONDS", "3600")),
    )
    parser.add_argument(
        "--max-horizon",
        type=int,
        default=int(os.environ.get("FORECAST_MAX_HORIZON", "6")),
    )
    args = parser.parse_args(argv)

    stop = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        print(f"Received signal {signum}; shutting down hourly worker.", flush=True)
        stop.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    env = os.environ.copy()
    src_path = str(REPO_ROOT / "src")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path

    while not stop.is_set():
        started = time.monotonic()
        print("Starting hourly forecast cycle...", flush=True)
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(FORECAST_SCRIPT),
                    "--max-horizon",
                    str(args.max_horizon),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                check=False,
            )
            print(
                f"Hourly forecast cycle exited with code {proc.returncode} "
                f"in {time.monotonic() - started:.1f}s",
                flush=True,
            )
        except Exception as exc:
            print(f"Hourly forecast cycle error: {exc}", flush=True)

        remaining = max(5.0, args.interval_seconds - (time.monotonic() - started))
        stop.wait(remaining)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
