-- Query 1: Row count and date range
SELECT
    COUNT(*)  AS total_rows,
    MIN(date) AS earliest_date,
    MAX(date) AS latest_date
FROM weather_raw;

-- Result:
-- total_rows | earliest_date | latest_date
-- 366        | 2023-01-01    | 2026-12-09


-- Query 2: Rows with at least one missing weather value
SELECT COUNT(*) AS rows_with_nulls
FROM weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum  IS NULL
   OR wind_speed_10m_max IS NULL;

-- Result:
-- rows_with_nulls
-- 0


-- Do the SQL results match the Python results from Step 4?
-- Yes. Both show 366 rows, an earliest date of 2023-01-01, and a latest date
-- of 2026-12-09.
--
-- Is the row count and latest date what I expected?
-- Not exactly. One year of daily data should be 365 rows ending on 2023-12-31,
-- but the table has 366 rows and ends on 2026-12-09. The extra row is the test
-- record I inserted in warmup_09.py (CRUD Q1, then updated in CRUD Q3), which
-- used today's date. project_09.py only wrote the 365 days of 2023, and
-- because it uses upsert, running it several times never added extra rows.