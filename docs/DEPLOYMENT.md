# Deployment Guide

## One-command Docker Compose Stack

Launch PostgreSQL + PostGIS, run all schema migrations automatically, and start the Prediction + Crowdsourcing API & Map Web UI:

```bash
export POSTGRES_PASSWORD="choose-a-strong-password"
docker compose -f docker-compose.prod.yml up -d --build
```

The interactive Map Web UI and REST API will be available at `http://localhost:8000` (with `--require-auth` enabled on write endpoints).

## Initial Data & Model Population

```bash
# 1. Ingest meters, policies, and recent transactions
docker compose -f docker-compose.prod.yml exec api python3 scripts/ingest_datasf.py
docker compose -f docker-compose.prod.yml exec api python3 scripts/load_database.py
docker compose -f docker-compose.prod.yml exec api python3 scripts/run_ingestion.py --source sfmta_meter_transactions

# 2. Run hourly state + forecast cycle (schedule hourly via cron/systemd)
docker compose -f docker-compose.prod.yml exec api python3 scripts/run_hourly_forecast.py

# 3. Evaluate & promote winning ML candidate
docker compose -f docker-compose.prod.yml exec api python3 scripts/promote_model.py --apply
```

## Exporting Verified Community Labels for Retraining

```bash
docker compose -f docker-compose.prod.yml exec api python3 scripts/export_verified_reports.py
```
