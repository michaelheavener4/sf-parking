-- V0.6 crowdsource hardening: GPS proximity metadata and peer confirmations.

ALTER TABLE spot_reports
    ADD COLUMN IF NOT EXISTS reporter_latitude double precision
        CHECK (reporter_latitude IS NULL OR reporter_latitude BETWEEN -90 AND 90),
    ADD COLUMN IF NOT EXISTS reporter_longitude double precision
        CHECK (reporter_longitude IS NULL OR reporter_longitude BETWEEN -180 AND 180),
    ADD COLUMN IF NOT EXISTS gps_verified boolean NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS confirmations_count integer NOT NULL DEFAULT 0;

CREATE TABLE IF NOT EXISTS spot_report_confirmations (
    confirmation_id   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    report_id         bigint NOT NULL REFERENCES spot_reports (report_id) ON DELETE CASCADE,
    user_id           text NOT NULL,
    agrees            boolean NOT NULL DEFAULT true,
    created_at        timestamptz NOT NULL DEFAULT now(),
    UNIQUE (report_id, user_id)
);

CREATE INDEX IF NOT EXISTS idx_spot_report_confirmations_report_id
    ON spot_report_confirmations (report_id);
