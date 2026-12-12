-- Query 1: Dates in weather_raw that have no row in weather_enriched
SELECT r.date
FROM weather_raw AS r
LEFT JOIN weather_enriched AS e
    ON r.date = e.date
WHERE e.date IS NULL
ORDER BY r.date;

-- Result BEFORE running transform_10.py:
-- rows returned: 366
-- first date:    2023-01-01
-- last date:     2026-12-09

-- Result AFTER running transform_10.py:
-- rows returned: 0 (Success. No rows returned)


-- Query 2: Good vs. not good days in weather_enriched
SELECT good_for_running, COUNT(*) AS days
FROM weather_enriched
GROUP BY good_for_running
ORDER BY good_for_running;

-- Result:
-- good_for_running | days
-- false            | 218
-- true             | 148


-- How did the result of Query 1 change between the two runs?
-- Before the transform it returned 366 rows (every date from 2023-01-01 to
-- 2026-12-09), because weather_enriched was empty. After the transform it
-- returned 0 rows, because every date in weather_raw now has a matching row in
-- weather_enriched. This shows the incremental check in Step 1 worked: the
-- script found exactly the 366 dates that were missing and processed all of
-- them. On the next run it found 0 to process and made no LLM calls.
--
-- Does the result of Query 2 match the good-day count from Step 5?
-- Yes. Query 2 shows 148 true and 218 false (366 total), and my Python code
-- printed "148 days are good for running" in Step 5 (and "148 of 366" in Step 2).
