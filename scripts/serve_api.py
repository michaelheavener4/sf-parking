"""Run the SF Parking Prediction API and interactive Map Web UI."""

from __future__ import annotations

import argparse

from sf_parking.api import run_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args(argv)
    run_server(host=args.host, port=args.port, database_url=args.database_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
