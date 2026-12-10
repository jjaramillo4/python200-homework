import os 
from dotenv import load_dotenv
from supabase import create_client, Client
from datetime import date

# --- Supabase Connection ---

# Q1
# supabase-py needs two pieces of information to connect:
#   1. Project URL - the address of my Supabase project (https://<project-id>.supabase.co)
#   2. API key (the anon/public key) - identifies and authenticates my app
# Both are in the Supabase dashboard under Project Settings (gear icon) -> API.
# They should never be hardcoded in a script because anyone who can see the code
# (for example, a public GitHub repo) could use them. With RLS disabled, the anon
# key can read and write my tables, and bots scrape committed keys within minutes.
# Instead, I store them in a .env file that is listed in .gitignore and load them
# with python-dotenv and os.getenv(). If a key ever leaks, I rotate it in the
# dashboard right away.

#Q2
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

# Q3
# Row Level Security (RLS) is a Postgres feature that Supabase turns on for every
# new table. It uses access policies to control which rows each user can read or
# write, for example "a user can only see rows where user_id matches their own id."
# When RLS is on and no policy exists, a request with the anon key returns no rows
# (an empty list, not an error), which can look like the table is empty.
# I disabled it for this course because the pipeline is a single script loading
# its own weather data. There are no separate users to protect from each other,
# so writing policies would add complexity without adding any protection.
# I would keep RLS enabled in any real app where many users share one database,
# like a banking app, a medical records portal, or a to-do app where each person
# should only see their own data. That matters even more because the anon key is
# meant to ship in frontend code where anyone can see it, so RLS policies are
# what actually protect the data.

# --- supabase-py CRUD ---

# CRUD Q1
def insert_test_record(supabase: Client) -> list:
    """Insert one test row into weather_raw with today's date."""
    record = {
        "date": date.today().isoformat(),
        "temperature_2m_max": 13.5,
        "temperature_2m_min": 2.1,
        "precipitation_sum": 0.0,
        "wind_speed_10m_max": 14.0,
    }
    response = supabase.table("weather_raw").insert(record).execute()
    print(f"Inserted test record: {response.data}")
    return response.data

# If I run insert_test_record() twice, the second call fails with a duplicate
# key error, because date is the primary key of weather_raw and today's date
# already exists. To make it safe to run multiple times, I would use upsert
# instead of insert:
#     supabase.table("weather_raw").upsert(record, on_conflict="date").execute()
# Upsert inserts the row if the date is new and updates it in place if the date
# already exists, so no matter how many times it runs there is exactly one row
# for today.

# CRUD Q2
def get_records_by_date_range(supabase: Client, start: str, end: str) -> list:
    """Return all rows from weather_raw where start <= date <= end."""
    response = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", start)
        .lte("date", end)
        .order("date")
        .execute()
    )
    return response.data

# CRUD Q3
# insert adds new rows and fails with a duplicate key error if a row with the
# same primary key already exists. upsert ("update or insert") checks the
# conflict column: if the key is new it inserts the row, and if the key already
# exists it updates that row in place instead of failing.
# I would choose insert when a duplicate means something went wrong and should
# stop the program, e.g. recording a new customer order, where a repeated order
# ID should raise an error instead of silently overwriting the original order.
# I would choose upsert when the same data may be written more than once and the
# latest values should win, e.g. this weather pipeline, which reloads all of
# 2023 from Open-Meteo every time it runs and should end up with exactly one
# row per date no matter how many times it runs.
def safe_upsert(supabase: Client, records: list) -> int:
    """Upsert records into weather_raw using date as the conflict key."""
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )
    count = len(response.data)
    print(f"Upserted {count} rows into weather_raw")
    return count

if __name__ == "__main__":
    supabase = get_client()
    result = supabase.table("weather_raw").select("date", count="exact").execute()
    print(f"Connected! weather_raw currently has {result.count} rows")

    # CRUD Q1 - run once, then comment this out (a second insert would fail)
    # insert_test_record(supabase)

    # CRUD Q2
    rows = get_records_by_date_range(supabase, "2026-12-01", "2026-12-31")
    print(f"Found {len(rows)} rows between 2026-12-01 and 2026-12-31:")
    for row in rows:
        print(row)

     # CRUD Q3 - same date as the Q1 row, but a new max temp (13.5 -> 14.0)
    test_records = [
         {
            "date": "2026-12-09",
            "temperature_2m_max": 14.0,
            "temperature_2m_min": 2.1,
            "precipitation_sum": 0.0,
            "wind_speed_10m_max": 14.0,
        }
     ]
    safe_upsert(supabase, test_records)
    print("After upsert:", get_records_by_date_range(supabase, "2026-12-09", "2026-12-09"))

    # --- Idempotency ---

# Idempotency Q1
# Idempotency matters for a data pipeline because pipelines get re-run all the
# time: after a crash, after a bug fix, after a network timeout, or because a
# scheduler triggers them again. If every run leaves the database in the same
# state, re-running is always safe and needs no manual cleanup. If not, every
# re-run risks duplicate or broken data.
# Example: a non-idempotent pipeline uses insert to load 365 days of weather into
# weather_raw in batches of 100, and it crashes after loading the first 200 rows.
# When I restart it from the beginning, the first batch tries to insert
# 2023-01-01 again. Because date is the primary key, the insert fails with a
# duplicate key error, and the pipeline can never finish until someone deletes
# the 200 rows by hand. If the table used an auto-increment id as its primary key
# instead, it would be worse: the restart would succeed and silently create 200
# duplicate days, so counts and totals (like yearly rainfall) would be wrong.
# With upsert on_conflict="date", the restart just updates the 200 existing rows
# and inserts the other 165, ending with exactly 365 rows.
    