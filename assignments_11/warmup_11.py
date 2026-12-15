# ============================================================
# Week 11 Warmup
# ============================================================
from prefect import task 
from prefect.logging import get_run_logger

# ============================================================
# Prefect Orchestration
# ============================================================

# --- Prefect Question 1 (comment) ---
# I would not run a decorator since the function is not contingent on database read and writes or network calls. Nothing can fail that a retry would fix
# @task is the decorator on the functions whereas @flow decorator is the container that calls the teask in order and shows up as single run in the UI.


# --- Prefect Question 2 (code) ---
# Write just the decorator line for a task named call_api that retries up to
# 3 times with a 30-second delay between attempts.
@task(retries=3, retry_delay_seconds=30)
def call_api():
    pass


# --- Prefect Question 3 (comment) ---
# Where to look: click Runs, then the flow run (random name, e.g. an animal),
# then click the failed transform task and open its Logs tab.
# What I'd find there:
# - The error type and message (e.g. KeyError: 'temperature_2m_max')
# - The traceback showing the file and line number where it crashed



# ============================================================
# Production Patterns
# ============================================================

# --- Production Question 1 (comment) ---
# raise_for_status() raises an exception if the API returns an error (4xx/5xx).
# With raise_for_status(): the task fails, Prefect retries it, and if it still
# fails, downstream tasks don't run, so nothing bad is written to the database.
# With print(): the task shows Completed, nothing retries, and downstream tasks
# run on bad data, crashing later with a confusing error or loading garbage.


# --- Production Question 2 (comment) ---
# load_raw already finished before the crash, so the re-run loads the same 365
# rows again. Upsert updates the existing rows instead of adding duplicates, so
# the re-run is safe. With plain insert, the re-run would fail with a duplicate
# key error on date (the primary key), and the pipeline would never reach transform.


# --- Production Question 3 (code) ---
# Task stub: decorator, function signature, and one log line using
# get_run_logger() that logs an INFO message with how many enrichment records
# were upserted. Takes enrichment_records (a list) as its argument.
@task
def load_enriched(enrichment_records: list) -> None:
    logger = get_run_logger()
    logger.info(f"Upserted {len(enrichment_records)} enrichment records")

# --- Production Question 4 (comment) ---
# How does the incremental processing check in transform contribute to
# idempotency? If you removed it and ran ML + LLM on all 365 records every
# time, what are the practical consequences (cost, time, data correctness)?
# The check looks up which dates are already in weather_enriched and skips them,
# so a re-run only processes new dates. After a crash, it picks up where it left
# off, and re-running gives the same result.
# Without it:
# - Cost: 365 LLM calls every run, paying again for work already done.
# - Time: minutes of LLM calls instead of seconds when nothing is new.
# - Correctness: the LLM words things differently each time, so good summaries
#   get overwritten, and an API failure could replace them with the fallback string.
