-- Add generic ingestion provenance columns to parking_meters and meter_policies,
-- and create the garage_availability table for V0.4 off-street facility tracking.

ALTER TABLE parking_meters
    ADD COLUMN IF NOT EXISTS source text,
    ADD COLUMN IF NOT EXISTS run_id bigint REFERENCES ingestion_runs (run_id),
    ADD COLUMN IF NOT EXISTS retrieved_at timestamptz;

ALTER TABLE meter_policies
    ADD COLUMN IF NOT EXISTS source text,
    ADD COLUMN IF NOT EXISTS run_id bigint REFERENCES ingestion_runs (run_id),
    ADD COLUMN IF NOT EXISTS retrieved_at timestamptz;

CREATE TABLE IF NOT EXISTS garage_availability (
    garage_id          text NOT NULL,
    observed_at        timestamptz NOT NULL,
    garage_name        text,
    address            text,
    latitude           double precision CHECK (latitude IS NULL OR latitude BETWEEN -90 AND 90),
    longitude          double precision CHECK (longitude IS NULL OR longitude BETWEEN -180 AND 180),
    total_spaces       integer CHECK (total_spaces IS NULL OR total_spaces >= 0),
    occupied_spaces    integer CHECK (occupied_spaces IS NULL OR occupied_spaces >= 0),
    available_spaces   integer CHECK (available_spaces IS NULL OR available_spaces >= 0),
    location           geography(Point, 4326)
        GENERATED ALWAYS AS (
            CASE
                WHEN latitude IS NOT NULL AND longitude IS NOT NULL THEN
                    ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)::geography
                ELSE NULL
            END
        ) STORED,
    source             text NOT NULL,
    run_id             bigint NOT NULL REFERENCES ingestion_runs (run_id),
    retrieved_at       timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (garage_id, observed_at)
);

CREATE INDEX IF NOT EXISTS idx_garage_availability_location_gist
    ON garage_availability USING gist (location);

CREATE INDEX IF NOT EXISTS idx_garage_availability_observed_at
    ON garage_availability (observed_at DESC);
