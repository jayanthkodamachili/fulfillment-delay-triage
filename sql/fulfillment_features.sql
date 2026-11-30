-- Production SQL feature extraction and rolling base-rate prior view
-- Compatible with PostgreSQL, Redshift, Databricks SQL, and SQLite 3.25+

CREATE TABLE IF NOT EXISTS fact_fulfillment_shipments (
    shipment_id INTEGER PRIMARY KEY,
    ship_date TEXT NOT NULL,
    regime TEXT NOT NULL,
    fc_id TEXT NOT NULL,
    carrier_id TEXT NOT NULL,
    dwell_hours REAL NOT NULL,
    lane_congestion_idx REAL NOT NULL,
    distance_km REAL NOT NULL,
    weather_risk_score REAL NOT NULL,
    split_load_flag INTEGER NOT NULL,
    is_delayed INTEGER NOT NULL
);

CREATE VIEW IF NOT EXISTS vw_shipment_triage_features AS
WITH daily_prior AS (
    SELECT
        ship_date,
        fc_id,
        COUNT(*) AS daily_shipments,
        SUM(is_delayed) AS daily_delays,
        CAST(SUM(is_delayed) AS REAL) / NULLIF(COUNT(*), 0) AS daily_delay_rate
    FROM fact_fulfillment_shipments
    GROUP BY ship_date, fc_id
),
rolling_prior AS (
    SELECT
        ship_date,
        fc_id,
        AVG(daily_delay_rate) OVER (
            PARTITION BY fc_id
            ORDER BY ship_date
            ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ) AS rolling_7d_delay_prior
    FROM daily_prior
)
SELECT
    s.shipment_id,
    s.ship_date,
    s.regime,
    s.fc_id,
    s.carrier_id,
    s.dwell_hours,
    s.lane_congestion_idx,
    s.distance_km,
    s.weather_risk_score,
    s.split_load_flag,
    COALESCE(r.rolling_7d_delay_prior, 0.08) AS rolling_7d_delay_prior,
    s.is_delayed
FROM fact_fulfillment_shipments s
LEFT JOIN rolling_prior r
    ON s.ship_date = r.ship_date
   AND s.fc_id = r.fc_id;
