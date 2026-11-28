"""DataSF adapter for SFMTA parking meter revenue transactions.

Dataset ``imvp-dq3v`` — "SFMTA Parking Meter Detailed Revenue Transactions":
one row per paid transaction at one meter. ``METER_EVENT_TYPE`` is NS (new
session) or AT (additional time on the same session), so sessions can be
reconstructed per meter; start/end times, payment type and amount support
duration, turnover and demand analysis.

All DataSF/Socrata specifics are confined to this module.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from ..datasf import (
    METER_POLICIES_DATASET,
    PARKING_METERS_DATASET,
    DataSFClient,
)
from ..ingestion.framework import IngestionRecord, InvalidRecord
from ..normalize import normalize_meter, normalize_policy

#: DataSF exposes ``session_start_dt``/``session_end_dt`` as Socrata *floating*
#: timestamps: wall-clock times with no offset, reported in the operating
#: agency's local clock. SFMTA meters operate on America/Los_Angeles time;
#: the observed session distribution (peak 09:00-16:00 with a hard stop at
#: 18:00) only makes sense as Pacific wall-clock time. See docs/ROADMAP.md.
SOURCE_TZ = ZoneInfo("America/Los_Angeles")

DATASET_ID = "imvp-dq3v"
ADAPTER_NAME = "sfmta_meter_transactions"

TARGET_TABLE = "meter_transactions"
COLUMNS = [
    "transmission_id",
    "post_id",
    "street_block",
    "payment_type",
    "meter_event_type",
    "session_start",
    "session_end",
    "duration_minutes",
    "gross_paid_amt",
]
CONFLICT_COLUMNS = ["transmission_id", "post_id"]

DEFAULT_WINDOW_DAYS = 7
DEFAULT_PAGE_SIZE = 50_000


def parse_socrata_timestamp(value: Any) -> datetime | None:
    """Parse a Socrata floating timestamp like ``2022-11-18T07:00:00.000``.

    Floating timestamps carry no offset and represent America/Los_Angeles
    wall-clock time, so the source zone is attached here and the value is
    returned as an aware datetime. PostgreSQL ``timestamptz`` then stores the
    correct absolute instant instead of misreading the wall clock as UTC.

    DST edge cases follow PEP 495 / :mod:`zoneinfo` semantics:

    - Ambiguous local times (fall-back, e.g. ``2025-11-02T01:30``) resolve to
      the *first* occurrence (``fold=0``, still PDT/UTC-7).
    - Nonexistent local times (spring-forward, e.g. ``2026-03-08T02:30``)
      keep the wall clock with the pre-transition offset; converting to UTC
      lands after the transition.
    """
    if value in (None, ""):
        return None
    parsed = datetime.fromisoformat(str(value))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=SOURCE_TZ)
    return parsed.astimezone(SOURCE_TZ)


def normalize_transaction(row: dict[str, Any]) -> IngestionRecord:
    """Normalize one raw DataSF transaction row.

    Raises ValueError for records missing required identity/timestamp fields;
    the adapter turns those into :class:`InvalidRecord` so a few bad rows do
    not abort an otherwise valid run.
    """
    transmission_id = (row.get("transmission_datetime") or "").strip()
    post_id = (row.get("post_id") or "").strip()
    if not transmission_id or not post_id:
        raise ValueError(f"transaction missing identity fields: {row!r}")

    session_start = parse_socrata_timestamp(row.get("session_start_dt"))
    if session_start is None:
        raise ValueError(f"transaction {transmission_id!r} has no session start")

    session_end = parse_socrata_timestamp(row.get("session_end_dt"))
    duration_minutes = None
    if session_end is not None:
        # Subtract absolute instants: Python ignores utcoffset when both
        # operands share the same tzinfo, which would silently report wall
        # clock elapsed time across DST transitions instead of real time.
        seconds = (
            session_end.astimezone(UTC) - session_start.astimezone(UTC)
        ).total_seconds()
        duration_minutes = int(seconds // 60)

    amount = row.get("gross_paid_amt")
    gross_paid_amt = float(amount) if amount not in (None, "") else None

    return IngestionRecord(
        key=(transmission_id, post_id),
        values={
            "transmission_id": transmission_id,
            "post_id": post_id,
            "street_block": row.get("street_block") or None,
            "payment_type": row.get("payment_type") or None,
            "meter_event_type": row.get("meter_event_type") or None,
            "session_start": session_start,
            "session_end": session_end,
            "duration_minutes": duration_minutes,
            "gross_paid_amt": gross_paid_amt,
        },
        source_timestamp=session_start,
    )


def _window_where(options: dict[str, Any], *, now: datetime | None = None) -> str:
    # DataSF floating timestamps are America/Los_Angeles wall-clock times, so
    # the rolling window boundary must be expressed on that clock. A naive
    # ``now`` is interpreted as UTC (never as source-local time); aware
    # datetimes are used as-is. The boundary is converted onto the source
    # clock and compared against a naive local string, keeping the Socrata
    # filter deterministic regardless of host timezone.
    if now is None:
        now = datetime.now(UTC)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    local_now = now.astimezone(SOURCE_TZ).replace(tzinfo=None)
    window_days = int(options.get("window_days", DEFAULT_WINDOW_DAYS))
    where = options.get("where")
    clauses = []
    if window_days > 0:
        since = (local_now - timedelta(days=window_days)).strftime("%Y-%m-%dT%H:%M:%S")
        clauses.append(f"session_start_dt >= '{since}'")
    if where:
        clauses.append(f"({where})")
    if not clauses:
        raise ValueError("refusing unbounded ingestion: set window_days or where")
    return " AND ".join(clauses)


class DataSFMeterTransactionsAdapter:
    """Streams normalized meter transactions from DataSF."""

    name = ADAPTER_NAME
    registry_key = "datasf_meter_transactions"
    target_table = TARGET_TABLE
    columns = COLUMNS
    conflict_columns = CONFLICT_COLUMNS

    def __init__(self, client: DataSFClient | None = None) -> None:
        self._client = client

    def _rows(self, options: dict[str, Any]) -> Iterable[dict[str, Any]]:
        client = self._client or DataSFClient(timeout=120)
        owned = self._client is None
        try:
            yield from client.iter_rows(
                DATASET_ID,
                where=_window_where(options),
                order=":id",
                batch_size=int(options.get("page_size", DEFAULT_PAGE_SIZE)),
            )
        finally:
            if owned:
                client.close()

    def fetch(self, options: dict[str, Any]) -> Iterable[IngestionRecord | InvalidRecord]:
        for raw in self._rows(options):
            try:
                yield normalize_transaction(raw)
            except (ValueError, TypeError, KeyError) as exc:
                yield InvalidRecord(error=f"{type(exc).__name__}: {exc}")


GARAGE_AVAILABILITY_DATASET = "qahs-fevu"


def normalize_garage_row(row: dict[str, Any]) -> IngestionRecord:
    """Normalize one DataSF off-street garage availability row (``qahs-fevu``)."""
    garage_id = str(row.get("garage_id") or row.get("facility_id") or row.get("id") or "").strip()
    if not garage_id:
        raise ValueError(f"garage row missing identifier: {row!r}")

    observed_at = (
        parse_socrata_timestamp(row.get("observed_at") or row.get("timestamp") or row.get("data_as_of"))
        or datetime.now(UTC)
    )

    def _opt_int(key: str) -> int | None:
        val = row.get(key)
        return None if val in (None, "") else int(float(val))

    def _opt_float(key: str) -> float | None:
        val = row.get(key)
        return None if val in (None, "") else float(val)

    total = _opt_int("total_spaces") or _opt_int("capacity")
    occupied = _opt_int("occupied_spaces") or _opt_int("occupied")
    available = _opt_int("available_spaces") or _opt_int("available")
    if available is None and total is not None and occupied is not None:
        available = max(0, total - occupied)

    return IngestionRecord(
        key=(garage_id, observed_at.isoformat()),
        values={
            "garage_id": garage_id,
            "observed_at": observed_at,
            "garage_name": row.get("garage_name") or row.get("facility_name") or row.get("name"),
            "address": row.get("address") or row.get("street_address"),
            "latitude": _opt_float("latitude"),
            "longitude": _opt_float("longitude"),
            "total_spaces": total,
            "occupied_spaces": occupied,
            "available_spaces": available,
        },
        source_timestamp=observed_at,
    )


class DataSFParkingMetersAdapter:
    """Streams normalized SFMTA parking meter inventory rows from DataSF."""

    name = "parking_meters"
    registry_key = "datasf_parking_meters"
    target_table = "parking_meters"
    columns = [
        "post_id",
        "parking_space_id",
        "latitude",
        "longitude",
        "active",
        "street_name",
        "street_number",
        "blockface_id",
        "meter_type",
        "street_id",
        "street_centerline_id",
        "data_as_of",
    ]
    conflict_columns = ["post_id"]

    def __init__(self, client: DataSFClient | None = None) -> None:
        self._client = client

    def fetch(self, options: dict[str, Any]) -> Iterable[IngestionRecord | InvalidRecord]:
        client = self._client or DataSFClient(timeout=120)
        owned = self._client is None
        try:
            for raw in client.iter_rows(
                PARKING_METERS_DATASET,
                where=options.get("where"),
                order=":id",
                batch_size=int(options.get("page_size", DEFAULT_PAGE_SIZE)),
            ):
                try:
                    meter = normalize_meter(raw)
                    if not meter.post_id:
                        raise ValueError("meter missing post_id")
                    yield IngestionRecord(
                        key=(meter.post_id,),
                        values={
                            "post_id": meter.post_id,
                            "parking_space_id": meter.parking_space_id,
                            "latitude": meter.latitude,
                            "longitude": meter.longitude,
                            "active": meter.active,
                            "street_name": meter.street_name,
                            "street_number": meter.street_number,
                            "blockface_id": meter.blockface_id,
                            "meter_type": meter.meter_type,
                            "street_id": meter.street_id,
                            "street_centerline_id": meter.street_centerline_id,
                            "data_as_of": meter.data_as_of,
                        },
                        source_timestamp=meter.data_as_of,
                    )
                except (ValueError, TypeError, KeyError) as exc:
                    yield InvalidRecord(error=f"{type(exc).__name__}: {exc}")
        finally:
            if owned:
                client.close()


class DataSFMeterPoliciesAdapter:
    """Streams normalized SFMTA meter policy rows from DataSF."""

    name = "meter_policies"
    registry_key = "datasf_meter_policies"
    target_table = "meter_policies"
    columns = [
        "post_id",
        "parking_space_id",
        "day_of_week",
        "start_time",
        "end_time",
        "hourly_rate",
        "time_limit_minutes",
        "start_date",
        "end_date",
        "schedule_type",
    ]
    conflict_columns = list(columns)

    def __init__(self, client: DataSFClient | None = None) -> None:
        self._client = client

    def fetch(self, options: dict[str, Any]) -> Iterable[IngestionRecord | InvalidRecord]:
        client = self._client or DataSFClient(timeout=120)
        owned = self._client is None
        try:
            for raw in client.iter_rows(
                METER_POLICIES_DATASET,
                where=options.get("where"),
                order=":id",
                batch_size=int(options.get("page_size", DEFAULT_PAGE_SIZE)),
            ):
                try:
                    policy = normalize_policy(raw)
                    yield IngestionRecord(
                        key=(
                            policy.post_id,
                            policy.parking_space_id,
                            policy.day_of_week,
                            policy.start_time.isoformat(),
                            policy.end_time.isoformat(),
                        ),
                        values={
                            "post_id": policy.post_id,
                            "parking_space_id": policy.parking_space_id,
                            "day_of_week": policy.day_of_week,
                            "start_time": policy.start_time.isoformat(),
                            "end_time": policy.end_time.isoformat(),
                            "hourly_rate": policy.hourly_rate,
                            "time_limit_minutes": policy.time_limit_minutes,
                            "start_date": policy.start_date.isoformat() if policy.start_date else None,
                            "end_date": policy.end_date.isoformat() if policy.end_date else None,
                            "schedule_type": policy.schedule_type,
                        },
                        source_timestamp=None,
                    )
                except (ValueError, TypeError, KeyError) as exc:
                    yield InvalidRecord(error=f"{type(exc).__name__}: {exc}")
        finally:
            if owned:
                client.close()


class DataSFGarageAvailabilityAdapter:
    """Streams off-street SF garage availability from DataSF (``qahs-fevu``)."""

    name = "sfmta_garage_availability"
    registry_key = "datasf_garage_availability"
    target_table = "garage_availability"
    columns = [
        "garage_id",
        "observed_at",
        "garage_name",
        "address",
        "latitude",
        "longitude",
        "total_spaces",
        "occupied_spaces",
        "available_spaces",
    ]
    conflict_columns = ["garage_id", "observed_at"]

    def __init__(self, client: DataSFClient | None = None) -> None:
        self._client = client

    def fetch(self, options: dict[str, Any]) -> Iterable[IngestionRecord | InvalidRecord]:
        client = self._client or DataSFClient(timeout=120)
        owned = self._client is None
        try:
            for raw in client.iter_rows(
                GARAGE_AVAILABILITY_DATASET,
                where=options.get("where"),
                order=":id",
                batch_size=int(options.get("page_size", 5_000)),
            ):
                try:
                    yield normalize_garage_row(raw)
                except (ValueError, TypeError, KeyError) as exc:
                    yield InvalidRecord(error=f"{type(exc).__name__}: {exc}")
        finally:
            if owned:
                client.close()


STREET_SWEEPING_DATASET = "yhqp-riqs"
PARKING_CITATIONS_DATASET = "ab4h-6ztd"

_WEEKDAY_MAP = {
    "mon": "Monday",
    "monday": "Monday",
    "tue": "Tuesday",
    "tues": "Tuesday",
    "tuesday": "Tuesday",
    "wed": "Wednesday",
    "wednesday": "Wednesday",
    "thu": "Thursday",
    "thur": "Thursday",
    "thurs": "Thursday",
    "thursday": "Thursday",
    "fri": "Friday",
    "friday": "Friday",
    "sat": "Saturday",
    "saturday": "Saturday",
    "sun": "Sunday",
    "sunday": "Sunday",
}


def _flag_bool(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "y", "yes", "true", "t"}


def normalize_sweeping_row(row: dict[str, Any]) -> IngestionRecord:
    """Normalize one DataSF street sweeping schedule row (``yhqp-riqs``)."""
    cnn = str(row.get("cnn") or "").strip()
    raw_day = str(row.get("weekday") or row.get("fullname") or "").strip().lower()
    weekday = _WEEKDAY_MAP.get(raw_day)
    if not cnn or not weekday:
        raise ValueError(f"street sweeping row missing cnn/weekday: {row!r}")

    from_hour = int(float(row["fromhour"]))
    to_hour = int(float(row["tohour"]))
    side = str(row.get("cnnrightleft") or "").strip()

    return IngestionRecord(
        key=(cnn, side, weekday, from_hour, to_hour),
        values={
            "cnn": cnn,
            "corridor": row.get("corridor") or None,
            "limits": row.get("limits") or None,
            "cnn_right_left": side,
            "block_side": row.get("blockside") or None,
            "weekday": weekday,
            "from_hour": from_hour,
            "to_hour": to_hour,
            "week1": _flag_bool(row.get("week1")),
            "week2": _flag_bool(row.get("week2")),
            "week3": _flag_bool(row.get("week3")),
            "week4": _flag_bool(row.get("week4")),
            "week5": _flag_bool(row.get("week5")),
            "holidays": _flag_bool(row.get("holidays")),
        },
        source_timestamp=None,
    )


def is_sweeping_active(schedule: dict[str, Any], local_dt: datetime) -> bool:
    """Return True if *schedule* prohibits parking at *local_dt* (Pacific time)."""
    if schedule.get("weekday") != local_dt.strftime("%A"):
        return False
    week_of_month = (local_dt.day - 1) // 7 + 1
    if not schedule.get(f"week{week_of_month}", False):
        return False
    from_hour = int(schedule["from_hour"])
    to_hour = int(schedule["to_hour"])
    return from_hour <= local_dt.hour < to_hour


def normalize_citation_row(row: dict[str, Any]) -> IngestionRecord:
    """Normalize one DataSF parking citation row (``ab4h-6ztd``)."""
    citation_number = str(row.get("citation_number") or "").strip()
    if not citation_number:
        raise ValueError(f"citation row missing citation_number: {row!r}")

    issued_at = parse_socrata_timestamp(row.get("citation_issued_datetime"))
    fine_raw = row.get("fine_amount")
    fine_amount = float(fine_raw) if fine_raw not in (None, "") else None

    geom = row.get("geom")
    lat = row.get("latitude")
    lon = row.get("longitude")
    if (lat in (None, "") or lon in (None, "")) and isinstance(geom, dict):
        coords = geom.get("coordinates")
        if isinstance(coords, list) and len(coords) >= 2:
            lon, lat = coords[0], coords[1]

    return IngestionRecord(
        key=(citation_number,),
        values={
            "citation_number": citation_number,
            "issued_at": issued_at,
            "violation_code": row.get("violation") or None,
            "violation_desc": row.get("violation_desc") or None,
            "street_location": row.get("citation_location") or None,
            "fine_amount": fine_amount,
            "latitude": float(lat) if lat not in (None, "") else None,
            "longitude": float(lon) if lon not in (None, "") else None,
        },
        source_timestamp=issued_at,
    )


class DataSFStreetSweepingAdapter:
    """Streams SFMTA street sweeping schedules from DataSF (``yhqp-riqs``)."""

    name = "sfmta_street_sweeping"
    registry_key = "datasf_street_sweeping"
    target_table = "street_sweeping_schedules"
    columns = [
        "cnn",
        "corridor",
        "limits",
        "cnn_right_left",
        "block_side",
        "weekday",
        "from_hour",
        "to_hour",
        "week1",
        "week2",
        "week3",
        "week4",
        "week5",
        "holidays",
    ]
    conflict_columns = ["cnn", "cnn_right_left", "weekday", "from_hour", "to_hour"]

    def __init__(self, client: DataSFClient | None = None) -> None:
        self._client = client

    def fetch(self, options: dict[str, Any]) -> Iterable[IngestionRecord | InvalidRecord]:
        client = self._client or DataSFClient(timeout=120)
        owned = self._client is None
        try:
            for raw in client.iter_rows(
                STREET_SWEEPING_DATASET,
                where=options.get("where"),
                order=":id",
                batch_size=int(options.get("page_size", DEFAULT_PAGE_SIZE)),
            ):
                try:
                    yield normalize_sweeping_row(raw)
                except (ValueError, TypeError, KeyError) as exc:
                    yield InvalidRecord(error=f"{type(exc).__name__}: {exc}")
        finally:
            if owned:
                client.close()


class DataSFParkingCitationsAdapter:
    """Streams SFMTA parking citations from DataSF (``ab4h-6ztd``)."""

    name = "sfmta_parking_citations"
    registry_key = "datasf_parking_citations"
    target_table = "parking_citations"
    columns = [
        "citation_number",
        "issued_at",
        "violation_code",
        "violation_desc",
        "street_location",
        "fine_amount",
        "latitude",
        "longitude",
    ]
    conflict_columns = ["citation_number"]

    def __init__(self, client: DataSFClient | None = None) -> None:
        self._client = client

    def fetch(self, options: dict[str, Any]) -> Iterable[IngestionRecord | InvalidRecord]:
        client = self._client or DataSFClient(timeout=120)
        owned = self._client is None
        try:
            window_days = int(options.get("window_days", 7))
            where = options.get("where")
            if not where and window_days > 0:
                since = (
                    datetime.now(UTC).astimezone(SOURCE_TZ).replace(tzinfo=None)
                    - timedelta(days=window_days)
                ).strftime("%Y-%m-%dT%H:%M:%S")
                where = f"citation_issued_datetime >= '{since}'"
            for raw in client.iter_rows(
                PARKING_CITATIONS_DATASET,
                where=where,
                order=":id",
                batch_size=int(options.get("page_size", DEFAULT_PAGE_SIZE)),
            ):
                try:
                    yield normalize_citation_row(raw)
                except (ValueError, TypeError, KeyError) as exc:
                    yield InvalidRecord(error=f"{type(exc).__name__}: {exc}")
        finally:
            if owned:
                client.close()
