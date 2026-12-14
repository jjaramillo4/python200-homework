# Video link:

# ============================================================
# Week 11 Capstone: Full ETL Pipeline
# Extract -> Load raw -> Transform (ML + LLM) -> Load enriched
# ============================================================


# ------------------------------------------------------------
# Imports and setup
# (env vars, Supabase client, WeatherClassifier from
#  models/weather_classifier.pkl, OpenAI client)
# ------------------------------------------------------------


# ------------------------------------------------------------
# Task 1: extract
# - @task(retries=2, retry_delay_seconds=10)
# - Open-Meteo archive API, 2023 daily data, same 4 variables as Week 4
# - raise_for_status()
# - Convert the columnar response into a list of row dicts
# - Print a confirmation with the record count
# - Return the list of row dicts
# ------------------------------------------------------------


# ------------------------------------------------------------
# Task 2: load_raw
# - @task(retries=2, retry_delay_seconds=5)
# - Upsert into weather_raw with on_conflict="date"
# - Print a confirmation with the upserted row count
# ------------------------------------------------------------


# ------------------------------------------------------------
# Task 3: transform
# - @task
# - Incremental check: fetch dates already in weather_enriched, skip them
# - Classify unprocessed records with WeatherClassifier (label + probability)
# - OpenAI one-sentence recommendation per record
# - Fallback string if the LLM call fails
# - Print progress every 50 records
# - Return the complete list of enrichment records
# ------------------------------------------------------------


# ------------------------------------------------------------
# Task 4: load_enriched
# - @task(retries=2, retry_delay_seconds=5)
# - Guard: if the list is empty, print a message and return early
# - Upsert into weather_enriched with on_conflict="date"
# - Print a confirmation with the upserted row count
# ------------------------------------------------------------


# ------------------------------------------------------------
# Flow
# - @flow(log_prints=True)
# - Call all four tasks in order
# - Print a final completion message
# ------------------------------------------------------------


# ------------------------------------------------------------
# Run the flow
# ------------------------------------------------------------
