# Video link: https://youtu.be/sicVgwE4_88

import requests
import os
from dotenv import load_dotenv
from supabase import create_client, Client

# Norcross, GA
LATITUDE = 33.94
LONGITUDE = -84.21
DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]

def get_client() -> Client:
    """Load Supabase credentials from .env and return a connected client."""
    load_dotenv()
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    if not url or not key:
        raise ValueError(
            "Missing SUPABASE_URL or SUPABASE_KEY. "
            "Check that .env exists and the variable names are spelled correctly."
        )

    return create_client(url, key)


# --- Step 1: Extract ---
def extract() -> dict:
    """Fetch 2023 daily weather for Norcross, GA from the Open-Meteo archive API."""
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
    print(
        f"Extract: got {len(daily['time'])} days "
        f"({daily['time'][0]} to {daily['time'][-1]}) "
        f"for lat {data['latitude']}, lon {data['longitude']}"
    )
    return daily

# --- Step 2: Transform ---
def transform(daily: dict) -> list:
    """Turn Open-Meteo's columnar response into one dict per day for weather_raw."""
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
    print(f"Transform: built {len(records)} records")
    print("First record:", records[0])
    print("Last record: ", records[-1])
    return records

# I expected 365 records because 2023 was not a leap year (Jan 1 - Dec 31),
# and I got 365. The API returned no missing (null) values in any of the four
# weather columns, so I did not need to drop any rows. If the numbers had been
# different, possible causes are a leap year (366 days), a wrong start_date or
# end_date, dropping rows that had null values, or the archive not having data
# yet for very recent dates.

# --- Step 3: Load ---
def load(supabase: Client, records: list) -> int:
    """Upsert all records into weather_raw, using date as the conflict key."""
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )
    count = len(response.data)
    print(f"Load: upserted {count} rows into weather_raw")
    return count

# I ran the script twice. Both runs printed "upserted 365 rows", and the total
# row count in weather_raw stayed at 366 (365 days of 2023 plus my warmup test
# row for 2026-12-09) instead of growing to 731. On the second run, upsert with
# on_conflict="date" updated the 365 existing rows in place instead of adding
# duplicates. That shows the load step is idempotent: running it again leaves
# the table in exactly the same state, so it is always safe to re-run.

# --- Step 4: Verify ---
def verify(supabase: Client) -> None:
    """Print the row count, date range, and the 2023-07-04 row from weather_raw."""
    total = supabase.table("weather_raw").select("date", count="exact").execute().count
    print(f"Verify: weather_raw has {total} rows")

    earliest = (
        supabase.table("weather_raw")
        .select("date")
        .order("date")
        .limit(1)
        .execute()
        .data[0]["date"]
    )
    latest = (
        supabase.table("weather_raw")
        .select("date")
        .order("date", desc=True)
        .limit(1)
        .execute()
        .data[0]["date"]
    )
    print(f"Verify: earliest date {earliest}, latest date {latest}")

    july = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", "2023-07-04")
        .order("date")
        .limit(1)
        .execute()
        .data
    )
    print("Verify: row for 2023-07-04 (or the next date after it):", july[0])

if __name__ == "__main__":
    daily = extract()
    records = transform(daily)
    supabase = get_client()
    load(supabase, records)
    verify(supabase)