# SF Parking Intelligence: Roadmap

## V0.1: Inventory + policies (done)

- 38,711 SFMTA parking meters in PostGIS (`parking_meters`, joined by `post_id`).
- 890,495 meter policy records (`meter_policies`), idempotent loads.
- Geographic queries: `find_meters_near(lat, lon, radius_m)`.
- Repeatable DataSF download/normalize pipeline into `data/raw/*.jsonl`.

## V0.2: Generic ingestion framework + provenance (current, issue #1)

Turn one-off ingestion scripts into a reusable data platform layer:

- [x] Generic source/adapter interface; adapters resolved from a registry.
- [x] Source registry: `config/sources.yaml`.
- [x] Provenance: `ingestion_runs` records source, start/finish, status,
      processed/stored/skipped counts, source timestamp and errors.
- [x] Per-record provenance: stored observations keep source identifiers,
      the originating `run_id` and the retrieval timestamp.
- [x] Idempotent ingestion for every adapter (stable conflict keys).
- [x] Freshness/health checks against per-source SLAs.
- [x] First adapter: SFMTA meter transactions (`imvp-dq3v`).

## Data-model findings (investigation, Aug 2026)

### Timestamp semantics (`imvp-dq3v` → `meter_transactions`)

`session_start_dt` / `session_end_dt` are Socrata **floating timestamps**:
wall-clock times with **no UTC offset**, reported on SFMTA's operating clock,
**America/Los_Angeles**. Evidence:

1. DataSF/Socrata define floating timestamps as agency-local time; SFMTA
   operates in San Francisco.
2. Observed distribution over 320k real sessions peaks at 09:00–16:00 with a
   hard stop at 18:00, matching SF metered hours on a Pacific clock.
   Interpreted as UTC they would fall at ~2–11 AM Pacific.
3. The inventory dataset's `data_as_of` (floating) vs `data_loaded_at`
   (Socrata load time) differ by roughly the Pacific offset plus lag.

Consequence: naive parsing stored these as if UTC, shifting every instant by
−7/−8 h. The adapter now attaches `America/Los_Angeles` before insert
(`sf_parking.adapters.datasf.parse_socrata_timestamp`) so `timestamptz`
columns carry true instants. DST rules (PEP 495): ambiguous fall-back times
resolve to the first occurrence (`fold=0`); nonexistent spring-forward times
keep the pre-transition offset. Session durations subtract absolute UTC
instants, so they stay correct across DST transitions. Existing rows were
retagged in place by the recorded one-time migration
`migration:retag_source_local_timestamps`.

### Identifier semantics: `post_id` is the join key (verified)

The suspected transaction↔inventory post_id mismatch was **not** a namespace
problem. Verified against live DataSF data:

- DataSF documents transaction `post_id` as the key into meters dataset
  `8vzz-qzz9`.
- All 13,776 distinct post_ids in production transactions match the current
  inventory exactly (same `NNN-NNNNN` format; no whitespace/case deltas).
- `post_id` is temporally stable: 99.3% of distinct post_ids from 2017-era
  transactions still exist in the 2026 inventory.
- Meters ↔ policies also join on `post_id` (26,136/26,137 policy post_ids
  match). `parking_space_id` exists in policy rows but the current inventory
  exposes it in **zero** rows, so it cannot serve as the join key today.

Root cause of the observed "zero matches": the production `parking_meters`
table was empty at measurement time (the docker volume was recreated after
the last manual `load_database.py` run), so any join returned nothing.

Model decisions:

- No foreign key on `meter_transactions.post_id`: transactions referencing
  retired meters are legitimate history and must survive inventory refreshes.
- Coverage drift is monitored instead, via
  `sf_parking.ingestion.health.post_id_coverage` (healthy ≥ 99%).

Implications for inference work: sessions can be joined to locations through
`post_id` directly; demand models should treat unmatched post_ids as retired/
new meters rather than data corruption, and all temporal features must be
computed in America/Los_Angeles time.

## V0.3: Canonical spatial/temporal model (current)

Foundation for treating sf-parking as a general SF urban data platform:

- [x] Canonical hierarchy: `streets → blockfaces → curb_segments →
      parking_spaces → meters` with PostGIS geometry where sources provide
      it and NULLs where they do not (see docs/CANONICAL_MODEL.md).
- [x] Temporal relationships: `meter_placements` and `parking_space_meters`
      carry validity ranges + exclusion constraints; inventory snapshots
      close superseded placements instead of overwriting history.
- [x] Projections run through the generic ingestion framework as derived
      sources (`canonical_projection:*`), with provenance, idempotency and
      health reporting identical to external adapters
      (`scripts/project_canonical.py`).
- [x] Unresolved identity is modelled honestly:
      `v_unresolved_transaction_posts`.
- [x] Parking-state feature layer: deterministic per-meter features and a
      documented baseline availability score (`sf_parking.features`,
      docs/PARKING_STATE.md). Explicitly not calibrated as a probability.
- [x] Point-in-time-safe backtesting harness for baselines with proxy-based
      evaluation, leakage tests, and breakdown metrics
      (sf_parking.backtest, docs/BACKTESTING.md).
- [ ] Curb-segment geometry source; space-level coordinates (no dataset yet).
- [x] Migrate legacy JSONL snapshot loads (`parking_meters`, `meter_policies`) onto the generic ingestion framework (`DataSFParkingMetersAdapter`, `DataSFMeterPoliciesAdapter`) with unified DB bootstrap (`scripts/bootstrap_db.py`).
- [ ] Policy-aware availability (blocked: DataSF emptied qq7v-hds4 on
      2026-08-24; awaiting republish or replacement dataset).

## V0.4: More sources & ML model promotion (in progress)

Adapters and accuracy upgrades without touching core loading code:

- [x] Off-street garage availability adapter (`qahs-fevu` → `garage_availability`, `DataSFGarageAvailabilityAdapter`).
- [ ] Parking citations, street sweeping schedules, and temporary closures / events.
- [x] Automated promotion-gate evaluator (`scripts/promote_model.py`) enforcing `docs/ML_SYSTEM.md` criteria and writing `models/active_model.json`.
- [ ] Run spatial, state-change, and event-driven tournaments on live production Postgres data and promote the calibrated winner into `scripts/run_hourly_forecast.py`.

## V0.5: User-facing Prediction API + Map Web UI (shipped foundation)

- [x] HTTP JSON API (`sf_parking.api`, `scripts/serve_api.py`):
  - `GET /api/health` — DB status & latest forecast slot
  - `GET /api/forecasts/slots` — available forecast timestamps
  - `GET /api/parking/nearby` — calibrated ML predictions + radius success probability + graceful inventory-only fallback
- [x] Mobile-responsive interactive Map Web UI (`src/sf_parking/web/index.html`) served at `/`: click anywhere in SF, choose arrival time and walk radius, inspect ranked spots and probability heat markers.
- [ ] Production deployment (managed Postgres/PostGIS, HTTPS reverse proxy, scheduled hourly forecast job, rate limiting).

## V0.6: Crowdsourced Spot Reporting & Points Engine (GasBuddy loop — foundation shipped)

Turn drivers into a live ground-truth sensor network that both rewards contributors and sharpens predictions:

- [x] PostGIS schema (`db/migrations/2026-11-28_crowdsource_reports.sql`): `spot_reports` (30-minute TTL, PostGIS point) and `user_points_ledger`.
- [x] REST API (`POST /api/reports`, `GET /api/reports/nearby`, `GET /api/users/{id}/points`) with points (+10 base, +5 meter-tagged bonus) and contributor tiers (`Scout`, `Spotter`, `Navigator`, `SF Legend`).
- [x] Real-time blending (`blend_report_probability`): fresh reports pull nearby meter availability predictions with exponential recency decay.
- [x] Web reporting controls in the Map UI (report Open/Taken from pin or meter popup).
- [x] Anti-abuse & verification foundation: GPS proximity check (`<=250m`), 60s per-user report cooldown, peer confirmation endpoint (`POST /api/reports/{id}/confirm`, +5 pts bonus), contributor leaderboard (`GET /api/leaderboard`), and verified-report ML label exporter (`scripts/export_verified_reports.py`).
- [ ] Authenticated user accounts (OAuth / Apple / Google sign-in) and feeding exported labels into scheduled ML retraining.

## V1.0: Native Mobile App (scaffold shipped)

Expo / React Native client (`mobile/`) consuming the existing REST API:

- [x] Expo + React Native scaffold (`mobile/App.tsx`, `mobile/src/api.ts`) with GPS-centered predictions, one-tap Open/Taken spot reporting, peer confirmations, and contributor leaderboard.
- [ ] Interactive native map view (`react-native-maps`), push arrival-time alerts, streaks/rewards, and App Store / Play Store release.
