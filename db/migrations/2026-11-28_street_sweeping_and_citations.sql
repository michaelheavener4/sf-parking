-- V0.4 context tables: SF street sweeping schedules (yhqp-riqs) and parking citations (ab4h-6ztd).

CREATE TABLE IF NOT EXISTS street_sweeping_schedules (
    cnn               text NOT NULL,
    corridor          text,
    limits            text,
    cnn_right_left    text NOT NULL DEFAULT '',
    block_side        text,
    weekday           text NOT NULL,
    from_hour         integer NOT NULL CHECK (from_hour BETWEEN 0 AND 24),
    to_hour           integer NOT NULL CHECK (to_hour BETWEEN 0 AND 24),
    week1             boolean NOT NULL DEFAULT false,
    week2             boolean NOT NULL DEFAULT false,
    week3             boolean NOT NULL DEFAULT false,
    week4             boolean NOT NULL DEFAULT false,
    week5             boolean NOT NULL DEFAULT false,
    holidays          boolean NOT NULL DEFAULT false,
    source            text NOT NULL,
    run_id            bigint NOT NULL REFERENCES ingestion_runs (run_id),
    retrieved_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (cnn, cnn_right_left, weekday, from_hour, to_hour)
);

CREATE INDEX IF NOT EXISTS idx_street_sweeping_weekday
    ON street_sweeping_schedules (weekday, from_hour, to_hour);

CREATE TABLE IF NOT EXISTS parking_citations (
    citation_number   text PRIMARY KEY,
    issued_at         timestamptz,
    violation_code    text,
    violation_desc    text,
    street_location   text,
    fine_amount       numeric(10, 2),
    latitude          double precision CHECK (latitude IS NULL OR latitude BETWEEN -90 AND 90),
    longitude         double precision CHECK (longitude IS NULL OR longitude BETWEEN -180 AND 180),
    location          geography(Point, 4326)
        GENERATED ALWAYS AS (
            CASE
                WHEN latitude IS NOT NULL AND longitude IS NOT NULL THEN
                    ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)::geography
                ELSE NULL
            END
        ) STORED,
    source            text NOT NULL,
    run_id            bigint NOT NULL REFERENCES ingestion_runs (run_id),
    retrieved_at      timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_parking_citations_location_gist
    ON parking_citations USING gist (location);

CREATE INDEX IF NOT EXISTS idx_parking_citations_issued_at
    ON parking_citations (issued_at DESC);
