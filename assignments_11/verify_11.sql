-- Query 1: Raw table summary
SELECT COUNT(*) as total_number, MAX(loaded_at) AS latest_loaded_at
FROM weather_raw;

-- Result:
-- total_number | latest_loaded_at
-- 365          | 2026-12-10 02:06:37.224813+00

-- Query 2: enriched table summary
SELECT COUNT(*) AS total_rows, MAX(enriched_at) AS latest_enriched_at, ROUND( (SELECT COUNT(*) 
FROM weather_enriched 
WHERE good_for_running = TRUE) * 100.0 / COUNT(*), 1 ) AS pct_good_days
FROM weather_enriched;

-- Result:
-- total_rows| latest_enriched_at            | pct_good_days
-- 365       | 2026-12-15 00:57:45.99313+00  | 40.3


-- Are the latest loaded_at and enriched_at from the run I just finished?
-- loaded_at: No. It is from my first Week 9 run (Dec 9 local time). load_raw
-- upserted all 365 rows, but they already existed, so they were updated, and
-- DEFAULT now() only fills in a value when a row is inserted.
-- enriched_at: Yes. Before the run I deleted the Nov-Dec rows from
-- weather_enriched, so transform skipped the other 304 dates and inserted those
-- 61 rows again, which gave them a new now() timestamp.
--
-- Is the percentage of good running days what I expected for Norcross, GA?
-- Yes. 40.3% makes sense because Georgia summers are hot: there are zero good
-- days in July and August, since highs go above 26°C. Most good days fall in
-- spring and fall.
