-- User accounts with hashed bearer tokens and daily reporting streaks (V0.6).

CREATE TABLE IF NOT EXISTS user_accounts (
    user_id          text PRIMARY KEY,
    display_name     text NOT NULL,
    email            text UNIQUE,
    token_hash       text NOT NULL UNIQUE,
    streak_days      integer NOT NULL DEFAULT 0 CHECK (streak_days >= 0),
    last_report_date date,
    created_at       timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_user_accounts_token_hash
    ON user_accounts (token_hash);
