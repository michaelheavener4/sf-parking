-- Crowdsourced spot reporting and GasBuddy-style points ledger (V0.6 foundation).
-- Enables users (web or mobile) to report real-time spot status (open/taken/blocked)
-- and earn points, while giving the prediction layer fresh ground-truth signals.

CREATE TABLE IF NOT EXISTS spot_reports (
    report_id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id           text NOT NULL,
    post_id           text,
    latitude          double precision NOT NULL CHECK (latitude BETWEEN -90 AND 90),
    longitude         double precision NOT NULL CHECK (longitude BETWEEN -180 AND 180),
    status            text NOT NULL CHECK (status IN ('open', 'taken', 'blocked', 'sweeping')),
    notes             text,
    reported_at       timestamptz NOT NULL DEFAULT now(),
    expires_at        timestamptz NOT NULL DEFAULT (now() + INTERVAL '30 minutes'),
    points_awarded    integer NOT NULL DEFAULT 10 CHECK (points_awarded >= 0),
    location          geography(Point, 4326)
        GENERATED ALWAYS AS (
            ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)::geography
        ) STORED
);

CREATE INDEX IF NOT EXISTS idx_spot_reports_location_gist
    ON spot_reports USING gist (location);

CREATE INDEX IF NOT EXISTS idx_spot_reports_reported_at
    ON spot_reports (reported_at DESC);

CREATE INDEX IF NOT EXISTS idx_spot_reports_post_id
    ON spot_reports (post_id)
    WHERE post_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS user_points_ledger (
    ledger_id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id           text NOT NULL,
    report_id         bigint REFERENCES spot_reports (report_id) ON DELETE SET NULL,
    points            integer NOT NULL,
    reason            text NOT NULL,
    created_at        timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_user_points_ledger_user_id
    ON user_points_ledger (user_id, created_at DESC);
