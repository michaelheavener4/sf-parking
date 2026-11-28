"""Unit tests for DB bootstrap, new DataSF adapters, and the prediction/reporting API."""

from __future__ import annotations

from pathlib import Path

import pytest

from sf_parking.adapters import (
    ADAPTERS,
    DataSFGarageAvailabilityAdapter,
    DataSFMeterPoliciesAdapter,
    DataSFParkingMetersAdapter,
)
from sf_parking.adapters.datasf import normalize_garage_row
from sf_parking.api import (
    APIValidationError,
    blend_report_probability,
    parse_nearby_params,
    points_for_report,
    tier_for_points,
    validate_report_payload,
    verify_gps_proximity,
)
from sf_parking.database import apply_migrations
from sf_parking.ingestion import load_sources, resolve_adapter

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_registry_resolves_all_datasf_adapters() -> None:
    sources = load_sources(REPO_ROOT / "config" / "sources.yaml")
    assert isinstance(resolve_adapter(sources["parking_meters"]), DataSFParkingMetersAdapter)
    assert isinstance(resolve_adapter(sources["meter_policies"]), DataSFMeterPoliciesAdapter)
    assert isinstance(
        resolve_adapter(sources["sfmta_garage_availability"]),
        DataSFGarageAvailabilityAdapter,
    )
    assert len(ADAPTERS) >= 4


def test_normalize_garage_row_computes_available_spaces() -> None:
    rec = normalize_garage_row(
        {
            "garage_id": "G-01",
            "garage_name": "Union Square Garage",
            "total_spaces": "1000",
            "occupied_spaces": "740",
            "latitude": "37.7879",
            "longitude": "-122.4075",
        }
    )
    assert rec.values["garage_id"] == "G-01"
    assert rec.values["available_spaces"] == 260
    assert rec.values["total_spaces"] == 1000


def test_apply_migrations_executes_in_sorted_order(tmp_path: Path) -> None:
    (tmp_path / "002_second.sql").write_text("SELECT 2;", encoding="utf-8")
    (tmp_path / "001_first.sql").write_text("SELECT 1;", encoding="utf-8")
    executed: list[str] = []

    class _FakeConn:
        def run(self, sql: str, **_kwargs):
            executed.append(sql)
            return []

    applied = apply_migrations(_FakeConn(), tmp_path)
    assert applied == ["001_first.sql", "002_second.sql"]
    assert "SELECT 1;" in executed and "SELECT 2;" in executed
    assert executed.index("SELECT 1;") < executed.index("SELECT 2;")


def test_parse_nearby_params_validates_inputs() -> None:
    q = parse_nearby_params(
        {
            "lat": ["37.7749"],
            "lon": ["-122.4194"],
            "radius": ["300"],
            "date": ["2026-11-28"],
            "hour": ["14"],
            "limit": ["15"],
        }
    )
    assert q.latitude == 37.7749
    assert q.longitude == -122.4194
    assert q.radius_m == 300.0
    assert q.local_hour == 14
    assert q.limit == 15

    with pytest.raises(APIValidationError):
        parse_nearby_params({"lat": ["37.7749"]})
    with pytest.raises(APIValidationError):
        parse_nearby_params({"lat": ["99.0"], "lon": ["-122.4"]})
    with pytest.raises(APIValidationError):
        parse_nearby_params({"lat": ["37.7"], "lon": ["-122.4"], "hour": ["25"]})


def test_validate_report_payload_and_points_tiers() -> None:
    clean = validate_report_payload(
        {
            "user_id": "driver-42",
            "latitude": 37.7763,
            "longitude": -122.4243,
            "status": "OPEN",
            "post_id": "123-45670",
            "notes": "Empty right in front of cafe",
        }
    )
    assert clean["status"] == "open"
    assert points_for_report(post_id=clean["post_id"]) == 15
    assert points_for_report(post_id=None) == 10
    assert tier_for_points(0) == "Scout"
    assert tier_for_points(50) == "Spotter"
    assert tier_for_points(200) == "Navigator"
    assert tier_for_points(500) == "SF Legend"

    with pytest.raises(APIValidationError):
        validate_report_payload({"user_id": "", "latitude": 37.7, "longitude": -122.4, "status": "open"})
    with pytest.raises(APIValidationError):
        validate_report_payload({"user_id": "u1", "latitude": 37.7, "longitude": -122.4, "status": "bogus"})


def test_blend_report_probability_decays_with_age() -> None:
    fresh_open = blend_report_probability(0.30, report_status="open", age_minutes=0.0)
    old_open = blend_report_probability(0.30, report_status="open", age_minutes=30.0)
    fresh_taken = blend_report_probability(0.80, report_status="taken", age_minutes=0.0)

    assert fresh_open > old_open > 0.30
    assert fresh_taken < 0.35


def test_verify_gps_proximity_enforces_distance_bound() -> None:
    assert (
        verify_gps_proximity(
            spot_latitude=37.7763,
            spot_longitude=-122.4243,
            reporter_latitude=None,
            reporter_longitude=None,
        )
        is False
    )
    assert (
        verify_gps_proximity(
            spot_latitude=37.7763,
            spot_longitude=-122.4243,
            reporter_latitude=37.7765,
            reporter_longitude=-122.4241,
        )
        is True
    )
    with pytest.raises(APIValidationError, match="from spot"):
        verify_gps_proximity(
            spot_latitude=37.7763,
            spot_longitude=-122.4243,
            reporter_latitude=37.8000,
            reporter_longitude=-122.4000,
        )


def test_promote_model_evaluates_tournament_gates() -> None:
    from scripts.export_verified_reports import status_to_availability_label
    from scripts.promote_model import evaluate_candidate_report

    passing = evaluate_candidate_report(
        {
            "model": "spatial_dynamic_delta_v1",
            "results": {
                "persistence": {"mae": 0.12},
                "state_change_reconstructed": {"mae": 0.09},
            },
            "transitions": {
                "0.1": {
                    "persistence": {"mae": 0.25},
                    "state_change": {"mae": 0.18},
                }
            },
        }
    )
    assert passing["eligible"] is True
    assert passing["mae_gain"] == pytest.approx(0.03)

    failing = evaluate_candidate_report(
        {
            "model": "worse_model",
            "results": {
                "persistence": {"mae": 0.10},
                "state_change_reconstructed": {"mae": 0.11},
            },
        }
    )
    assert failing["eligible"] is False

    assert status_to_availability_label("open") == 1.0
    assert status_to_availability_label("taken") == 0.0


def test_auth_tokens_and_daily_streaks() -> None:
    from datetime import date

    from sf_parking.auth import (
        STREAK_BONUS_POINTS,
        compute_next_streak,
        generate_token,
        hash_token,
        parse_bearer_token,
    )

    tok = generate_token()
    assert tok.startswith("sfp_")
    assert len(hash_token(tok)) == 64
    assert hash_token(tok) != tok

    assert parse_bearer_token(f"Bearer {tok}") == tok
    assert parse_bearer_token(f"bearer {tok}") == tok
    assert parse_bearer_token("Basic abc") is None
    assert parse_bearer_token(None) is None

    today = date(2026, 11, 28)
    assert compute_next_streak(current_streak=0, last_report_date=None, today=today) == (1, 0)
    assert compute_next_streak(current_streak=2, last_report_date=today, today=today) == (2, 0)
    assert compute_next_streak(
        current_streak=2, last_report_date=date(2026, 11, 27), today=today
    ) == (3, STREAK_BONUS_POINTS)
    assert compute_next_streak(
        current_streak=5, last_report_date=date(2026, 11, 20), today=today
    ) == (1, 0)
