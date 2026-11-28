"""Bootstrap PostgreSQL + PostGIS with the base schema and all migrations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sf_parking.database import bootstrap_database, connect

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schema",
        type=Path,
        default=REPO_ROOT / "db" / "schema.sql",
    )
    parser.add_argument(
        "--migrations-dir",
        type=Path,
        default=REPO_ROOT / "db" / "migrations",
    )
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args(argv)

    conn = connect(args.database_url)
    try:
        applied = bootstrap_database(
            conn,
            schema_path=args.schema,
            migrations_dir=args.migrations_dir,
        )
    finally:
        conn.close()

    print(
        json.dumps(
            {
                "schema": str(args.schema),
                "migrations_applied": applied,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
