"""HTTP JSON API and web UI server for SF Parking Intelligence.

Exposes mobile-ready REST endpoints for:
- Nearby parking space availability predictions (ML + calibration + live reports)
- Available forecast time slots
- GasBuddy-style crowdsourced spot reporting and user points ledger
- Service health & freshness
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
from zoneinfo import ZoneInfo

from .auth import (
    authenticate_token,
    compute_next_streak,
    parse_bearer_token,
    register_user,
)
from .calibration import load_calibrator
from .database import connect, transaction
from .decision import ParkingCandidate, radius_probability, rank_candidates
from .engine import haversine_m

SF_TZ = ZoneInfo("America/Los_Angeles")
REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_INDEX = Path(__file__).resolve().parent / "web" / "index.html"
DEFAULT_CALIBRATOR = REPO_ROOT / "models" / "paid_state_probability_calibrator.json"

VALID_REPORT_STATUSES = frozenset({"open", "taken", "blocked", "sweeping"})
BASE_REPORT_POINTS = 10
METER_TAGGED_BONUS_POINTS = 5
CONFIRMATION_POINTS = 5
MAX_GPS_DISTANCE_M = 250.0
REPORT_COOLDOWN_SECONDS = 60


class APIValidationError(ValueError):
    """Raised when client query parameters or JSON payloads are invalid."""


def points_for_report(*, post_id: str | None) -> int:
    """Calculate points awarded for a crowdsourced spot report."""
    bonus = METER_TAGGED_BONUS_POINTS if post_id else 0
    return BASE_REPORT_POINTS + bonus


def tier_for_points(total_points: int) -> str:
    """Map cumulative points to a GasBuddy-style contributor tier."""
    if total_points >= 500:
        return "SF Legend"
    if total_points >= 200:
        return "Navigator"
    if total_points >= 50:
        return "Spotter"
    return "Scout"


def blend_report_probability(
    model_prob: float,
    *,
    report_status: str,
    age_minutes: float,
    half_life_minutes: float = 10.0,
) -> float:
    """Blend a fresh crowdsourced spot report into the model probability.

    Fresh reports strongly pull the predicted probability toward open (0.92) or
    unavailable (0.08), decaying exponentially with age so stale reports
    smoothly revert to the ML forecast.
    """
    if age_minutes < 0:
        age_minutes = 0.0
    decay = math.exp(-math.log(2.0) * (age_minutes / max(1.0, half_life_minutes)))
    weight = 0.75 * decay
    target = 0.92 if report_status == "open" else 0.08
    blended = (1.0 - weight) * model_prob + weight * target
    return max(0.01, min(0.99, blended))


@dataclass(frozen=True, slots=True)
class NearbyQuery:
    latitude: float
    longitude: float
    radius_m: float
    target_utc: datetime
    local_date: str
    local_hour: int
    limit: int
    model_version: str | None


def parse_nearby_params(params: dict[str, list[str]]) -> NearbyQuery:
    """Validate and parse query parameters for ``GET /api/parking/nearby``."""
    def _first(key: str, default: str | None = None) -> str | None:
        vals = params.get(key)
        return vals[0] if vals else default

    raw_lat = _first("lat")
    raw_lon = _first("lon")
    if raw_lat is None or raw_lon is None:
        raise APIValidationError("lat and lon query parameters are required")

    try:
        lat = float(raw_lat)
        lon = float(raw_lon)
    except ValueError as exc:
        raise APIValidationError("lat and lon must be valid numbers") from exc

    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise APIValidationError("lat/lon coordinates out of range")

    try:
        radius_m = float(_first("radius", "250") or "250")
    except ValueError as exc:
        raise APIValidationError("radius must be a number") from exc
    if not (25.0 <= radius_m <= 2000.0):
        raise APIValidationError("radius must be between 25 and 2000 meters")

    try:
        limit = int(_first("limit", "20") or "20")
    except ValueError as exc:
        raise APIValidationError("limit must be an integer") from exc
    if not (1 <= limit <= 100):
        raise APIValidationError("limit must be between 1 and 100")

    now_sf = datetime.now(SF_TZ)
    date_str = _first("date") or now_sf.strftime("%Y-%m-%d")
    raw_hour = _first("hour")
    if raw_hour is None:
        hour = now_sf.hour
    else:
        try:
            hour = int(raw_hour)
        except ValueError as exc:
            raise APIValidationError("hour must be an integer 0..23") from exc
    if not (0 <= hour <= 23):
        raise APIValidationError("hour must be between 0 and 23")

    try:
        local_dt = datetime.strptime(date_str, "%Y-%m-%d").replace(hour=hour, tzinfo=SF_TZ)
    except ValueError as exc:
        raise APIValidationError("date must be formatted as YYYY-MM-DD") from exc

    return NearbyQuery(
        latitude=lat,
        longitude=lon,
        radius_m=radius_m,
        target_utc=local_dt.astimezone(UTC),
        local_date=date_str,
        local_hour=hour,
        limit=limit,
        model_version=_first("model_version") or None,
    )


def verify_gps_proximity(
    *,
    spot_latitude: float,
    spot_longitude: float,
    reporter_latitude: float | None,
    reporter_longitude: float | None,
    max_distance_m: float = MAX_GPS_DISTANCE_M,
) -> bool:
    """Verify reporter GPS is within *max_distance_m* of the reported spot.

    Returns ``True`` when reporter coordinates are supplied and within range,
    ``False`` when reporter GPS is omitted, and raises ``APIValidationError``
    when the reporter is too far away (anti-spoofing / anti-spam).
    """
    if reporter_latitude is None and reporter_longitude is None:
        return False
    if reporter_latitude is None or reporter_longitude is None:
        raise APIValidationError(
            "reporter_latitude and reporter_longitude must both be provided"
        )
    if not (-90.0 <= reporter_latitude <= 90.0 and -180.0 <= reporter_longitude <= 180.0):
        raise APIValidationError("reporter GPS coordinates out of range")
    distance = haversine_m(
        spot_latitude, spot_longitude, reporter_latitude, reporter_longitude
    )
    if distance > max_distance_m:
        raise APIValidationError(
            f"reporter GPS is {distance:.0f}m from spot (max {max_distance_m:.0f}m)"
        )
    return True


def validate_report_payload(payload: Any) -> dict[str, Any]:
    """Validate JSON body for ``POST /api/reports``."""
    if not isinstance(payload, dict):
        raise APIValidationError("JSON body must be an object")

    user_id = str(payload.get("user_id") or "").strip()
    if not user_id or len(user_id) > 64:
        raise APIValidationError("user_id is required (1..64 characters)")

    status = str(payload.get("status") or "").strip().lower()
    if status not in VALID_REPORT_STATUSES:
        raise APIValidationError(
            f"status must be one of {sorted(VALID_REPORT_STATUSES)}"
        )

    try:
        lat = float(payload["latitude"])
        lon = float(payload["longitude"])
    except (KeyError, TypeError, ValueError) as exc:
        raise APIValidationError("valid numeric latitude and longitude are required") from exc

    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise APIValidationError("latitude/longitude out of range")

    rep_lat_raw = payload.get("reporter_latitude")
    rep_lon_raw = payload.get("reporter_longitude")
    try:
        rep_lat = float(rep_lat_raw) if rep_lat_raw not in (None, "") else None
        rep_lon = float(rep_lon_raw) if rep_lon_raw not in (None, "") else None
    except (TypeError, ValueError) as exc:
        raise APIValidationError("reporter GPS coordinates must be numeric") from exc

    gps_verified = verify_gps_proximity(
        spot_latitude=lat,
        spot_longitude=lon,
        reporter_latitude=rep_lat,
        reporter_longitude=rep_lon,
    )

    post_id_raw = payload.get("post_id")
    post_id = str(post_id_raw).strip() if post_id_raw not in (None, "") else None
    notes_raw = payload.get("notes")
    notes = str(notes_raw).strip()[:280] if notes_raw not in (None, "") else None

    return {
        "user_id": user_id,
        "latitude": lat,
        "longitude": lon,
        "reporter_latitude": rep_lat,
        "reporter_longitude": rep_lon,
        "gps_verified": gps_verified,
        "status": status,
        "post_id": post_id,
        "notes": notes,
    }


def query_nearby_parking(
    conn: Any,
    query: NearbyQuery,
    *,
    calibrator_path: Path = DEFAULT_CALIBRATOR,
) -> dict[str, Any]:
    """Return ranked nearby parking predictions and recent community reports."""
    recent_reports = query_nearby_reports(
        conn,
        latitude=query.latitude,
        longitude=query.longitude,
        radius_m=query.radius_m,
        since_minutes=30,
    )
    report_by_post: dict[str, dict[str, Any]] = {}
    for rep in recent_reports:
        if rep["post_id"] and rep["post_id"] not in report_by_post:
            report_by_post[rep["post_id"]] = rep

    version_clause = "AND f.model_version = :model_version" if query.model_version else ""
    sql = f"""
        SELECT f.post_id, m.street_number, m.street_name, m.meter_type,
               m.latitude, m.longitude,
               ST_Distance(
                   m.location,
                   ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography
               ) AS distance_m,
               f.predicted_availability, f.target_slot, f.hours_ahead, f.model_version
        FROM parking_state_forecasts f
        JOIN parking_meters m ON m.post_id = f.post_id
        WHERE f.target_slot = :target
          AND m.location IS NOT NULL
          AND m.active = true
          AND ST_DWithin(
              m.location,
              ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography,
              :radius
          )
          {version_clause}
        ORDER BY f.predicted_availability DESC,
                 m.location <-> ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography
        LIMIT :top
    """
    params: dict[str, Any] = {
        "target": query.target_utc,
        "lon": query.longitude,
        "lat": query.latitude,
        "radius": query.radius_m,
        "top": query.limit,
    }
    if query.model_version:
        params["model_version"] = query.model_version

    rows = conn.run(sql, **params)
    if not rows:
        # Graceful fallback: return nearby active meters from inventory.
        inv_rows = conn.run(
            """
            SELECT post_id, street_number, street_name, meter_type,
                   latitude, longitude,
                   ST_Distance(
                       location,
                       ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography
                   ) AS distance_m
            FROM parking_meters
            WHERE location IS NOT NULL
              AND active = true
              AND ST_DWithin(
                  location,
                  ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography,
                  :radius
              )
            ORDER BY distance_m ASC
            LIMIT :top
            """,
            lon=query.longitude,
            lat=query.latitude,
            radius=query.radius_m,
            top=query.limit,
        )
        spots = [
            {
                "post_id": r[0],
                "street": f"{r[1] or ''} {r[2] or ''}".strip() or r[0],
                "meter_type": r[3],
                "latitude": float(r[4]),
                "longitude": float(r[5]),
                "distance_m": round(float(r[6]), 1),
                "availability_probability": None,
                "confidence": "inventory",
                "recent_report": report_by_post.get(r[0]),
            }
            for r in inv_rows
        ]
        return {
            "mode": "inventory_only",
            "query": {
                "latitude": query.latitude,
                "longitude": query.longitude,
                "radius_m": query.radius_m,
                "local_date": query.local_date,
                "local_hour": query.local_hour,
                "target_utc": query.target_utc.isoformat(),
            },
            "radius_success_probability": None,
            "model_version": None,
            "spots": spots,
            "community_reports": recent_reports,
        }

    coords_by_post = {r[0]: (float(r[4]), float(r[5])) for r in rows}
    model_version = rows[0][10]
    candidates = [
        ParkingCandidate(
            post_id=r[0],
            availability=float(r[7]),
            distance_m=float(r[6]),
            street=f"{r[1] or ''} {r[2] or ''}".strip(),
            meter_type=r[3],
        )
        for r in rows
    ]

    if calibrator_path.exists():
        cal = load_calibrator(calibrator_path)
        probs = cal.predict([c.availability for c in candidates])
        candidates = [
            ParkingCandidate(
                c.post_id,
                c.availability,
                c.distance_m,
                c.street,
                c.meter_type,
                float(probs[i]),
            )
            for i, c in enumerate(candidates)
        ]

    # Blend any fresh crowdsourced report (< 30m) matching a meter's post_id.
    blended_candidates: list[ParkingCandidate] = []
    for c in candidates:
        rep = report_by_post.get(c.post_id)
        if rep is not None:
            base_p = c.calibrated_probability if c.calibrated_probability is not None else c.availability
            adj_p = blend_report_probability(
                base_p,
                report_status=rep["status"],
                age_minutes=rep["age_minutes"],
            )
            blended_candidates.append(
                ParkingCandidate(
                    c.post_id,
                    c.availability,
                    c.distance_m,
                    c.street,
                    c.meter_type,
                    adj_p,
                )
            )
        else:
            blended_candidates.append(c)

    ranked = rank_candidates(blended_candidates)
    rp = radius_probability(blended_candidates)

    spots = []
    for item in ranked:
        lat_m, lon_m = coords_by_post[item.candidate.post_id]
        spots.append(
            {
                "post_id": item.candidate.post_id,
                "street": item.candidate.street or item.candidate.post_id,
                "meter_type": item.candidate.meter_type,
                "latitude": lat_m,
                "longitude": lon_m,
                "distance_m": round(item.candidate.distance_m, 1),
                "availability_probability": round(item.probability, 4),
                "confidence": item.confidence,
                "score": round(item.score, 4),
                "recent_report": report_by_post.get(item.candidate.post_id),
            }
        )

    return {
        "mode": "forecast",
        "query": {
            "latitude": query.latitude,
            "longitude": query.longitude,
            "radius_m": query.radius_m,
            "local_date": query.local_date,
            "local_hour": query.local_hour,
            "target_utc": query.target_utc.isoformat(),
        },
        "radius_success_probability": round(float(rp), 4),
        "model_version": model_version,
        "spots": spots,
        "community_reports": recent_reports,
    }


def query_nearby_reports(
    conn: Any,
    *,
    latitude: float,
    longitude: float,
    radius_m: float = 250.0,
    since_minutes: int = 30,
) -> list[dict[str, Any]]:
    """Fetch active crowdsourced spot reports near a coordinate."""
    cutoff = datetime.now(UTC) - timedelta(minutes=since_minutes)
    try:
        rows = conn.run(
            """
            SELECT report_id, user_id, post_id, latitude, longitude,
                   status, notes, reported_at, points_awarded,
                   ST_Distance(
                       location,
                       ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography
                   ) AS distance_m
            FROM spot_reports
            WHERE reported_at >= :cutoff
              AND expires_at > now()
              AND ST_DWithin(
                  location,
                  ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography,
                  :radius
              )
            ORDER BY reported_at DESC
            LIMIT 50
            """,
            cutoff=cutoff,
            lon=longitude,
            lat=latitude,
            radius=radius_m,
        )
    except Exception:
        # Table may not exist yet on an unmigrated DB.
        return []

    now_utc = datetime.now(UTC)
    reports = []
    for r in rows:
        reported_at = r[7]
        age_min = max(0.0, (now_utc - reported_at).total_seconds() / 60.0)
        reports.append(
            {
                "report_id": int(r[0]),
                "user_id": r[1],
                "post_id": r[2],
                "latitude": float(r[3]),
                "longitude": float(r[4]),
                "status": r[5],
                "notes": r[6],
                "reported_at": reported_at.isoformat(),
                "age_minutes": round(age_min, 1),
                "points_awarded": int(r[8]),
                "distance_m": round(float(r[9]), 1),
            }
        )
    return reports


def submit_spot_report(conn: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Store a crowdsourced spot report and award GasBuddy-style points."""
    awarded = points_for_report(post_id=payload["post_id"])
    reason = "spot_report_meter" if payload["post_id"] else "spot_report"
    cooldown_cutoff = datetime.now(UTC) - timedelta(seconds=REPORT_COOLDOWN_SECONDS)
    with transaction(conn):
        recent = conn.run(
            """
            SELECT 1 FROM spot_reports
            WHERE user_id = :user_id AND reported_at >= :cutoff
            LIMIT 1
            """,
            user_id=payload["user_id"],
            cutoff=cooldown_cutoff,
        )
        if recent:
            raise APIValidationError(
                f"please wait {REPORT_COOLDOWN_SECONDS}s between spot reports"
            )

        report_id = int(
            conn.run(
                """
                INSERT INTO spot_reports
                    (user_id, post_id, latitude, longitude,
                     reporter_latitude, reporter_longitude, gps_verified,
                     status, notes, points_awarded)
                VALUES
                    (:user_id, :post_id, :lat, :lon,
                     :rep_lat, :rep_lon, :gps_verified,
                     :status, :notes, :points)
                RETURNING report_id
                """,
                user_id=payload["user_id"],
                post_id=payload["post_id"],
                lat=payload["latitude"],
                lon=payload["longitude"],
                rep_lat=payload.get("reporter_latitude"),
                rep_lon=payload.get("reporter_longitude"),
                gps_verified=bool(payload.get("gps_verified", False)),
                status=payload["status"],
                notes=payload["notes"],
                points=awarded,
            )[0][0]
        )
        conn.run(
            """
            INSERT INTO user_points_ledger (user_id, report_id, points, reason)
            VALUES (:user_id, :report_id, :points, :reason)
            """,
            user_id=payload["user_id"],
            report_id=report_id,
            points=awarded,
            reason=reason,
        )

        # Update daily streak if user has an account and award consecutive-day bonus.
        streak_days = 0
        streak_bonus = 0
        try:
            acct_rows = conn.run(
                """
                SELECT streak_days, last_report_date
                FROM user_accounts
                WHERE user_id = :user_id
                LIMIT 1
                """,
                user_id=payload["user_id"],
            )
            if acct_rows:
                today_sf = datetime.now(SF_TZ).date()
                streak_days, streak_bonus = compute_next_streak(
                    current_streak=int(acct_rows[0][0]),
                    last_report_date=acct_rows[0][1],
                    today=today_sf,
                )
                conn.run(
                    """
                    UPDATE user_accounts
                    SET streak_days = :streak, last_report_date = :today
                    WHERE user_id = :user_id
                    """,
                    streak=streak_days,
                    today=today_sf,
                    user_id=payload["user_id"],
                )
                if streak_bonus > 0:
                    conn.run(
                        """
                        INSERT INTO user_points_ledger (user_id, report_id, points, reason)
                        VALUES (:user_id, :report_id, :points, 'daily_streak_bonus')
                        """,
                        user_id=payload["user_id"],
                        report_id=report_id,
                        points=streak_bonus,
                    )
        except Exception:
            pass

        total_points = int(
            conn.run(
                "SELECT COALESCE(SUM(points), 0) FROM user_points_ledger WHERE user_id = :user_id",
                user_id=payload["user_id"],
            )[0][0]
        )

    return {
        "report_id": report_id,
        "status": payload["status"],
        "gps_verified": bool(payload.get("gps_verified", False)),
        "points_awarded": awarded + streak_bonus,
        "streak_days": streak_days,
        "streak_bonus": streak_bonus,
        "total_points": total_points,
        "tier": tier_for_points(total_points),
    }


def confirm_spot_report(
    conn: Any,
    *,
    report_id: int,
    user_id: str,
    agrees: bool = True,
) -> dict[str, Any]:
    """Peer-confirm another user's spot report and award confirmation bonuses."""
    clean_user = str(user_id or "").strip()
    if not clean_user or len(clean_user) > 64:
        raise APIValidationError("user_id is required (1..64 characters)")

    with transaction(conn):
        rows = conn.run(
            "SELECT user_id, status FROM spot_reports WHERE report_id = :rid",
            rid=report_id,
        )
        if not rows:
            raise APIValidationError(f"report {report_id} not found")
        reporter_id = rows[0][0]
        if reporter_id == clean_user:
            raise APIValidationError("cannot confirm your own spot report")

        inserted = conn.run(
            """
            INSERT INTO spot_report_confirmations (report_id, user_id, agrees)
            VALUES (:rid, :uid, :agrees)
            ON CONFLICT (report_id, user_id) DO NOTHING
            RETURNING confirmation_id
            """,
            rid=report_id,
            uid=clean_user,
            agrees=agrees,
        )
        if not inserted:
            raise APIValidationError("you have already confirmed this report")

        awarded = CONFIRMATION_POINTS
        conn.run(
            """
            INSERT INTO user_points_ledger (user_id, report_id, points, reason)
            VALUES (:uid, :rid, :points, 'peer_confirmation')
            """,
            uid=clean_user,
            rid=report_id,
            points=awarded,
        )
        if agrees:
            conn.run(
                """
                UPDATE spot_reports
                SET confirmations_count = confirmations_count + 1
                WHERE report_id = :rid
                """,
                rid=report_id,
            )
            conn.run(
                """
                INSERT INTO user_points_ledger (user_id, report_id, points, reason)
                VALUES (:uid, :rid, :points, 'confirmation_bonus')
                """,
                uid=reporter_id,
                rid=report_id,
                points=CONFIRMATION_POINTS,
            )

        total_points = int(
            conn.run(
                "SELECT COALESCE(SUM(points), 0) FROM user_points_ledger WHERE user_id = :uid",
                uid=clean_user,
            )[0][0]
        )

    return {
        "report_id": report_id,
        "agrees": agrees,
        "points_awarded": awarded,
        "total_points": total_points,
        "tier": tier_for_points(total_points),
    }


def query_leaderboard(conn: Any, *, limit: int = 20) -> list[dict[str, Any]]:
    """Return top SF Parking contributors ranked by total points."""
    capped = max(1, min(100, int(limit)))
    rows = conn.run(
        f"""
        SELECT user_id, COALESCE(SUM(points), 0) AS total_points, COUNT(*) AS entries
        FROM user_points_ledger
        GROUP BY user_id
        ORDER BY total_points DESC, user_id ASC
        LIMIT {capped}
        """
    )
    return [
        {
            "rank": idx,
            "user_id": r[0],
            "total_points": int(r[1]),
            "contributions": int(r[2]),
            "tier": tier_for_points(int(r[1])),
        }
        for idx, r in enumerate(rows, 1)
    ]


def query_user_points(conn: Any, user_id: str) -> dict[str, Any]:
    """Return a user's points balance, contributor tier, and report count."""
    row = conn.run(
        """
        SELECT COALESCE(SUM(points), 0), COUNT(*)
        FROM user_points_ledger
        WHERE user_id = :user_id
        """,
        user_id=user_id,
    )[0]
    total_points = int(row[0])
    return {
        "user_id": user_id,
        "total_points": total_points,
        "report_count": int(row[1]),
        "tier": tier_for_points(total_points),
    }


def _make_handler(
    database_url: str | None = None,
    *,
    require_auth: bool = False,
) -> type[BaseHTTPRequestHandler]:
    class ParkingAPIHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def _resolve_user(self, conn: Any, fallback_user_id: str | None) -> str | None:
            token = parse_bearer_token(self.headers.get("Authorization"))
            if token:
                acct = authenticate_token(conn, token)
                if acct is None:
                    raise APIValidationError("invalid bearer token")
                return acct["user_id"]
            if require_auth:
                raise APIValidationError("Authorization: Bearer <token> is required")
            return fallback_user_id

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            params = parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                if WEB_INDEX.exists():
                    self._send_html(WEB_INDEX.read_bytes())
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "web UI not found"})
                return

            if path == "/api/health":
                conn = connect(database_url)
                try:
                    meters = int(conn.run("SELECT count(*) FROM parking_meters")[0][0])
                    latest_slot = None
                    try:
                        slot_row = conn.run(
                            "SELECT max(target_slot) FROM parking_state_forecasts"
                        )
                        if slot_row and slot_row[0][0] is not None:
                            latest_slot = slot_row[0][0].isoformat()
                    except Exception:
                        latest_slot = None
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "ok",
                            "meters": meters,
                            "latest_forecast_slot": latest_slot,
                        },
                    )
                finally:
                    conn.close()
                return

            if path == "/api/forecasts/slots":
                conn = connect(database_url)
                try:
                    rows = conn.run(
                        """
                        SELECT target_slot, count(*)
                        FROM parking_state_forecasts
                        GROUP BY target_slot
                        ORDER BY target_slot DESC
                        LIMIT 48
                        """
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "slots": [
                                {"target_slot": r[0].isoformat(), "meters": int(r[1])}
                                for r in rows
                            ]
                        },
                    )
                finally:
                    conn.close()
                return

            if path == "/api/parking/nearby":
                try:
                    query = parse_nearby_params(params)
                except APIValidationError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                conn = connect(database_url)
                try:
                    result = query_nearby_parking(conn, query)
                    self._send_json(HTTPStatus.OK, result)
                finally:
                    conn.close()
                return

            if path == "/api/reports/nearby":
                try:
                    query = parse_nearby_params(params)
                except APIValidationError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                since_min = int((params.get("since_minutes") or ["30"])[0])
                conn = connect(database_url)
                try:
                    reports = query_nearby_reports(
                        conn,
                        latitude=query.latitude,
                        longitude=query.longitude,
                        radius_m=query.radius_m,
                        since_minutes=max(1, min(180, since_min)),
                    )
                    self._send_json(HTTPStatus.OK, {"reports": reports})
                finally:
                    conn.close()
                return

            if path == "/api/auth/me":
                token = parse_bearer_token(self.headers.get("Authorization"))
                if not token:
                    self._send_json(
                        HTTPStatus.UNAUTHORIZED,
                        {"error": "Authorization: Bearer <token> required"},
                    )
                    return
                conn = connect(database_url)
                try:
                    acct = authenticate_token(conn, token)
                    if acct is None:
                        self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "invalid token"})
                        return
                    pts = query_user_points(conn, acct["user_id"])
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            **acct,
                            "total_points": pts["total_points"],
                            "report_count": pts["report_count"],
                            "tier": pts["tier"],
                        },
                    )
                finally:
                    conn.close()
                return

            if path == "/api/leaderboard":
                raw_limit = (params.get("limit") or ["20"])[0]
                try:
                    lim = int(raw_limit)
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid limit"})
                    return
                conn = connect(database_url)
                try:
                    self._send_json(
                        HTTPStatus.OK,
                        {"leaderboard": query_leaderboard(conn, limit=lim)},
                    )
                finally:
                    conn.close()
                return

            if path.startswith("/api/users/") and path.endswith("/points"):
                user_id = unquote(path[len("/api/users/") : -len("/points")]).strip("/")
                if not user_id or len(user_id) > 64:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid user_id"})
                    return
                conn = connect(database_url)
                try:
                    self._send_json(HTTPStatus.OK, query_user_points(conn, user_id))
                finally:
                    conn.close()
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/auth/register":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length <= 0 or length > 4_096:
                        raise APIValidationError("invalid request body size")
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    if not isinstance(body, dict):
                        raise APIValidationError("JSON body must be an object")
                    display_name = str(body.get("display_name") or "").strip()
                    email = body.get("email")
                    if not display_name:
                        raise APIValidationError("display_name is required")
                except (ValueError, APIValidationError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                conn = connect(database_url)
                try:
                    created = register_user(conn, display_name=display_name, email=email)
                    self._send_json(HTTPStatus.CREATED, created)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                finally:
                    conn.close()
                return

            if path.startswith("/api/reports/") and path.endswith("/confirm"):
                raw_id = path[len("/api/reports/") : -len("/confirm")].strip("/")
                try:
                    report_id = int(raw_id)
                    length = int(self.headers.get("Content-Length", "0"))
                    if length <= 0 or length > 4_096:
                        raise APIValidationError("invalid request body size")
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    if not isinstance(body, dict):
                        raise APIValidationError("JSON body must be an object")
                    fallback_uid = str(body.get("user_id") or "").strip()
                    agrees = bool(body.get("agrees", True))
                except (ValueError, APIValidationError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                conn = connect(database_url)
                try:
                    uid = self._resolve_user(conn, fallback_uid)
                    result = confirm_spot_report(
                        conn, report_id=report_id, user_id=uid or "", agrees=agrees
                    )
                    self._send_json(HTTPStatus.OK, result)
                except APIValidationError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                finally:
                    conn.close()
                return

            if path != "/api/reports":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 16_384:
                    raise APIValidationError("invalid request body size")
                raw = self.rfile.read(length)
                raw_body = json.loads(raw.decode("utf-8"))
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            conn = connect(database_url)
            try:
                if isinstance(raw_body, dict):
                    resolved_uid = self._resolve_user(
                        conn, str(raw_body.get("user_id") or "").strip() or None
                    )
                    if resolved_uid:
                        raw_body["user_id"] = resolved_uid
                payload = validate_report_payload(raw_body)
                result = submit_spot_report(conn, payload)
                self._send_json(HTTPStatus.CREATED, result)
            except APIValidationError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            finally:
                conn.close()

    return ParkingAPIHandler


def run_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    database_url: str | None = None,
    require_auth: bool = False,
) -> None:
    """Start the threaded HTTP server for the API and Map Web UI."""
    server = ThreadingHTTPServer(
        (host, port), _make_handler(database_url, require_auth=require_auth)
    )
    print(f"SF Parking API + Map UI listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
