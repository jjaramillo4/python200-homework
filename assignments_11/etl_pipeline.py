# Video link: https://youtu.be/IPRSF_3Ws4I

# ============================================================
# Week 11 Capstone: Full ETL Pipeline
# Extract -> Load raw -> Transform (ML + LLM) -> Load enriched
# ============================================================


# ------------------------------------------------------------
# Imports and setup
# (env vars, Supabase client, WeatherClassifier from
#  models/weather_classifier.pkl, OpenAI client)
# ------------------------------------------------------------
import os
import requests
from dotenv import load_dotenv
from supabase import create_client
from pathlib import Path
from weather_model import WeatherClassifier
from openai import OpenAI
from prefect import flow, task


load_dotenv()
supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
MODEL_PATH = Path(__file__).parent /"models"/ "weather_classifier.pkl"
classifier = WeatherClassifier(MODEL_PATH)
openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

LATITUDE = 33.94
LONGITUDE = -84.21
DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]


# ------------------------------------------------------------
# Task 1: extract
# - @task(retries=2, retry_delay_seconds=10)
# - Open-Meteo archive API, 2023 daily data, same 4 variables as Week 4
# - raise_for_status()
# - Convert the columnar response into a list of row dicts
# - Print a confirmation with the record count
# - Return the list of row dicts
# ------------------------------------------------------------
@task(retries=2, retry_delay_seconds=10)
def extract() -> list:
    """Fetch 2023 daily weather for Norcross, GA and return one dict per day."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "daily": DAILY_VARIABLES,
        "timezone": "America/New_York",
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()
    daily = data["daily"]

    # Columnar response -> one dict per day
    records = [
        {
            "date": daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum": daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i],
        }
        for i in range(len(daily["time"]))
    ]

    print(
        f"Extract: got {len(records)} records "
        f"({records[0]['date']} to {records[-1]['date']}) "
        f"for lat {data['latitude']}, lon {data['longitude']}"
    )
    return records


# ------------------------------------------------------------
# Task 2: load_raw
# - @task(retries=2, retry_delay_seconds=5)
# - Upsert into weather_raw with on_conflict="date"
# - Print a confirmation with the upserted row count
# ------------------------------------------------------------
@task(retries=2, retry_delay_seconds=5)
def load_raw(records: list) -> int:
    """Upsert all records into weather_raw, using date as the conflict key."""
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )
    count = len(response.data)
    print(f"Load raw: upserted {count} rows into weather_raw")
    return count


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

# Plain helper functions (not tasks) used by the transform task.
SYSTEM_PROMPT = (
    "You write one-sentence running recommendations for a daily weather app. "
    "You will get one day's weather and a machine learning model's prediction. "
    "Write exactly one sentence that agrees with the model's prediction and "
    "mentions the conditions that matter most (temperature, rain, or wind). "
    "If the model's probability is between 20% and 80%, say conditions are borderline. "
    "Do not use bullet points, headers, or phrases like 'Based on the data'."
)
FALLBACK = "Recommendation unavailable."


def make_user_message(row: dict, record: dict) -> str:
    """Describe one day's weather and the ML prediction for the LLM."""
    prediction = "good for running" if record["good_for_running"] else "not good for running"
    return (
        f"Date: {row['date']}\n"
        f"High: {row['temperature_2m_max']}°C, Low: {row['temperature_2m_min']}°C\n"
        f"Precipitation: {row['precipitation_sum']} mm\n"
        f"Max wind speed: {row['wind_speed_10m_max']} km/h\n"
        f"Model prediction: {prediction}\n"
        f"Model's probability that the day is good for running: {record['confidence']:.0%}"
    )


def classify(records: list) -> list:
    """Run the Week 4 classifier and build one enrichment record per day"""
    predictions = classifier.predict(records)
    enrichment_records = [
        {
            "date": row["date"],
            "good_for_running": pred.label == "good",
            "confidence": round(pred.probability, 4),
        }
        for row, pred in zip(records, predictions)
    ]

    good = sum(r["good_for_running"] for r in enrichment_records)
    confidences = [r["confidence"] for r in enrichment_records]
    print(
        f"Classify: {good} of {len(enrichment_records)} days are good for running; "
        f"confidence range {min(confidences):.2f} - {max(confidences):.2f}"
    )
    return enrichment_records


def enrich(enrichment_records: list, records: list) -> list:
    """Add a one-sentence LLM recommendation to each enrichment record."""
    for i, (record, row) in enumerate(zip(enrichment_records, records), start=1):
        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": make_user_message(row, record)},
                ],
                max_tokens=100,
            )
            summary = response.choices[0].message.content
            record["llm_summary"] = summary.strip() if summary else FALLBACK
        except Exception as e:
            print(f" LLM error on {record['date']}:{e}")
            record["llm_summary"] = FALLBACK

        if i % 50 == 0:
            print(f" Enriched {i} / {len(enrichment_records)} records")
    failed = sum(r["llm_summary"] == FALLBACK for r in enrichment_records)
    print(f"Enrich: done, {failed} records used the fallback")
    return enrichment_records


@task
def transform(records: list) -> list:
    """Classify and enrich only the records that are not in weather_enriched yet."""
    # Incremental check: skip dates that are already enriched
    enriched_dates = {
        row["date"]
        for row in supabase.table("weather_enriched").select("date").execute().data
    }
    to_process = [row for row in records if row["date"] not in enriched_dates]
    print(
        f"Transform: {len(records)} records, "
        f"{len(enriched_dates)} already enriched, "
        f"{len(to_process)} to process this run"
    )

    if not to_process:
        print("Transform: nothing new to enrich")
        return []

    enrichment_records = classify(to_process)
    enrichment_records = enrich(enrichment_records, to_process)
    return enrichment_records


# ------------------------------------------------------------
# Task 4: load_enriched
# - @task(retries=2, retry_delay_seconds=5)
# - Guard: if the list is empty, print a message and return early
# - Upsert into weather_enriched with on_conflict="date"
# - Print a confirmation with the upserted row count
# ------------------------------------------------------------
@task(retries=2, retry_delay_seconds=5)
def load_enriched(enrichment_records: list) -> int:
    """Upsert enrichment records into weather_enriched, using date as the conflict key."""
    if not enrichment_records:
        print("Load enriched: nothing to load")
        return 0

    response = (
        supabase.table("weather_enriched")
        .upsert(enrichment_records, on_conflict="date")
        .execute()
    )
    count = len(response.data)
    print(f"Load enriched: upserted {count} rows into weather_enriched")
    return count


# ------------------------------------------------------------
# Flow
# - @flow(log_prints=True)
# - Call all four tasks in order
# - Print a final completion message
# ------------------------------------------------------------
@flow(log_prints=True)
def etl_pipeline():
    raw_records = extract()
    load_raw(raw_records)
    enrichment_records = transform(raw_records)
    load_enriched(enrichment_records)
    print("Pipeline complete")

# ------------------------------------------------------------
# Run the flow
# ------------------------------------------------------------
if __name__ == "__main__":
    etl_pipeline()