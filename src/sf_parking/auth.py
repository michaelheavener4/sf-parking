"""Lightweight bearer-token authentication and daily streak helpers.

Uses stdlib ``secrets`` + ``hashlib.sha256`` so the API has zero external
crypto dependencies while never storing raw bearer tokens in PostgreSQL.
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import date, timedelta
from typing import Any

from .database import transaction

STREAK_BONUS_POINTS = 5


def generate_token() -> str:
    """Generate a URL-safe random bearer token."""
    return f"sfp_{secrets.token_urlsafe(32)}"


def hash_token(token: str) -> str:
    """Return the hex SHA-256 digest of a bearer token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def parse_bearer_token(auth_header: str | None) -> str | None:
    """Extract the bearer token from an ``Authorization`` header."""
    if not auth_header:
        return None
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def compute_next_streak(
    *,
    current_streak: int,
    last_report_date: date | None,
    today: date,
) -> tuple[int, int]:
    """Compute ``(new_streak_days, streak_bonus_points)`` for a report on *today*.

    - First report ever or after a gap (>1 day): streak resets to 1, no bonus.
    - Additional report on the same day: streak unchanged, no duplicate bonus.
    - First report on the consecutive next day: streak increments and awards
      ``STREAK_BONUS_POINTS``.
    """
    if last_report_date is None:
        return 1, 0
    if last_report_date == today:
        return max(1, current_streak), 0
    if last_report_date == today - timedelta(days=1):
        return max(1, current_streak) + 1, STREAK_BONUS_POINTS
    return 1, 0


def register_user(
    conn: Any,
    *,
    display_name: str,
    email: str | None = None,
) -> dict[str, Any]:
    """Create a user account and return its one-time raw bearer token."""
    clean_name = display_name.strip()[:64]
    if not clean_name:
        raise ValueError("display_name is required")
    clean_email = email.strip().lower()[:120] if email and email.strip() else None
    user_id = f"usr_{secrets.token_hex(8)}"
    token = generate_token()
    token_digest = hash_token(token)

    with transaction(conn):
        conn.run(
            """
            INSERT INTO user_accounts (user_id, display_name, email, token_hash)
            VALUES (:uid, :name, :email, :token_hash)
            """,
            uid=user_id,
            name=clean_name,
            email=clean_email,
            token_hash=token_digest,
        )

    return {
        "user_id": user_id,
        "display_name": clean_name,
        "email": clean_email,
        "token": token,
        "streak_days": 0,
    }


def authenticate_token(conn: Any, token: str) -> dict[str, Any] | None:
    """Look up a user account by bearer token; returns ``None`` if invalid."""
    rows = conn.run(
        """
        SELECT user_id, display_name, email, streak_days, last_report_date
        FROM user_accounts
        WHERE token_hash = :token_hash
        LIMIT 1
        """,
        token_hash=hash_token(token),
    )
    if not rows:
        return None
    r = rows[0]
    return {
        "user_id": r[0],
        "display_name": r[1],
        "email": r[2],
        "streak_days": int(r[3]),
        "last_report_date": r[4],
    }
