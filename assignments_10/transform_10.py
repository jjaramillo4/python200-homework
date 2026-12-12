# Video link: https://youtu.be/UMV61YRw3II

import os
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


# --- Step 1: Incremental read ---
@task
def read_new_records() -> list:
    """Return the weather_raw rows that are not in weather_enriched yet."""
    raw_rows = supabase.table("weather_raw").select("*").order("date").execute().data
    enriched_dates = {
        row["date"]
        for row in supabase.table("weather_enriched").select("date").execute().data
    }
    
    to_process = [row for row in raw_rows if row["date"] not in enriched_dates]

    print(
        f"Read: {len(raw_rows)} raw records, "
        f"{len(enriched_dates)} already enriched, "
        f"{len(to_process)} to process this run"
    )

    return to_process

# --- Step 2: ML transform ---
@task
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

# --- Step 3: LLM transform ---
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
@task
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

# --- Step 4: Load ---
@task
def load(enrichment_records: list) -> int:
    """Upsert enrichment records into weather_enriched, using date as the conflict key."""
    response = (
        supabase.table("weather_enriched")
        .upsert(enrichment_records, on_conflict="date")
        .execute()
    )
    count = len(response.data)
    print(f"Load: upserted {count} rows into weather_enriched")
    return count

# --- Step 5: Verify ---
@task
def verify() -> None:
    """Print the row count, 5 sample rows, and the good-day count from weather_enriched."""
    total = supabase.table("weather_enriched").select("date", count="exact").execute().count
    print(f"Verify: weather_enriched has {total} rows")

    sample = (
        supabase.table("weather_enriched")
        .select("date, good_for_running, confidence, llm_summary")
        .order("date")
        .limit(5)
        .execute()
        .data
    )
    print("Verify: 5 sample rows:")
    for row in sample:
        print(f" {row['date']} | good={row['good_for_running']} | conf={row['confidence']:.2f}")
        print(f" {row['llm_summary']}")

    good = (
        supabase.table("weather_enriched")
        .select("date", count="exact")
        .eq("good_for_running", True)
        .execute()
        .count 
    )

    print(f"Verify: {good} days are good for running")

# I looked at a few LLM summaries in weather_enriched, and most match both the
# weather and the model's prediction. A good one is 2023-03-10: "With a high of
# 18.4°C, 7.8 mm of rain, and winds reaching 24.7 km/h, it's clearly not a good
# day for running." It agrees with the model and names the exact numbers that
# make the day bad.
# One that seems off is 2023-05-11: "With a high temperature of 26.8°C and a
# chance of light rain, the conditions are clearly not good for running today."
# That day had only 0.3 mm of rain, so rain is not a real reason, and "chance
# of" sounds like a forecast even though this is historical data. The high of
# 26.8°C is barely over my labeling rule's 26°C cutoff, but the KNN model gave
# it 0% probability, so the LLM sounded certain and stretched small details to
# justify the prediction. The weak summary comes from the model being
# overconfident near its cutoff and the LLM being told to agree with it.


@flow(log_prints=True)
def double_transform_flow():
    records = read_new_records()
    if not records:
        print("Nothing to do - all records already enriched.")
    else:
        enrichment_records = classify(records)
        enrichment_records = enrich(enrichment_records, records)
        load(enrichment_records)
    verify()

if __name__=="__main__":
    double_transform_flow()


# --- Step 8: Reflect ---
# My classifier was trained on 2023 weather for Norcross, GA, and in Week 9 I
# loaded the same city (same coordinates, 33.94, -84.21) and the same year, so
# the features match what the model learned and I expect its predictions to be
# accurate. The catch is that 80% of these days were in its training data, so
# the results look better than they would on new data. Its 91.8% test accuracy
# is the more honest estimate. If I had loaded a different city, like Denver or
# Miami, I would expect worse predictions, because the model only learned what
# good running weather looks like in Norcross's climate.
# The LLM cannot override the classifier: the prediction is already made, and
# my prompt tells the LLM to agree with it, so the LLM is purely additive. The
# upside is that every summary matches the stored label. The downside is that
# when the model is wrong or overconfident, the LLM explains the mistake in a
# confident sentence and can even invent a reason, like "chance of light rain"
# on 2023-05-11, which makes errors harder to spot.
# At 50,000 records my main concern would be latency: at about 1 second per
# call, running the LLM calls one at a time would take around 14 hours. Cost
# matters less (about $2.50 with gpt-4o-mini). I would send calls concurrently
# or use OpenAI's Batch API, which is cheaper, and I would upsert in batches
# (for example every 500 records) instead of once at the end, so a crash
# halfway through does not throw away hours of paid LLM work.