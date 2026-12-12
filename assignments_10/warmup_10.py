import re
import time

from dotenv import load_dotenv
from openai import OpenAI

# --- ML vs. LLM in Pipelines ---

# ML/LLM Q1
# The ML classifier takes the four numeric weather features and returns a label
# ("good" or "skip") and a probability. It was trained on labeled data, so it is
# fast, cheap, and gives the same answer every time for the same input. The LLM
# takes those same features plus the prediction and writes one plain-English
# sentence a runner can act on. A classifier cannot write language, and an LLM is
# overkill for a yes/no decision on four numbers, so each does the job it is
# built for.
# If I swapped them, the LLM would make the good/skip call slowly, at a cost per
# record, and could answer differently for the same day or return text that is
# not a valid label. I also could not measure its accuracy the way I measured the
# classifier in Week 3. The ML model could not write the recommendation at all,
# because the only thing it can output is a class and a probability.

# ML/LLM Q2
# 1. Date string to day-of-week: deterministic code, because datetime gives the
#    one correct answer every time, instantly and for free.
# 2. Job posting level from freeform text: an LLM, because the input is
#    unstructured text that needs reading comprehension and there is no labeled
#    training set.
# 3. Customer churn from 15 numeric features with labels: a trained ML model,
#    because structured numeric input with labeled data is exactly what a
#    classifier is built for.
# 4. Normalizing city names: an LLM, because the spellings are unpredictable and
#    a list of rules would never cover them all (for a small, known list, a
#    lookup dictionary would be enough).
# 5. Summing revenue figures: deterministic code, because arithmetic has one
#    right answer and an LLM is slow, costs money, and can get math wrong.

# ML/LLM Q3
# Incremental processing means the transform only works on records it has not
# processed yet. Before classifying, the script reads the dates already in
# weather_enriched and skips them, so each run only does new work.
# If the script re-processed all 365 records every run, every run would make 365
# OpenAI calls again, paying twice for work already done and taking several
# minutes instead of seconds. The waste grows with the data: a daily job that
# re-processes the whole history gets slower and more expensive every day.
# It also hurts correctness. The LLM does not write the same sentence twice, so
# the upsert would overwrite every stored summary with new text on every run,
# and the data would keep changing even though the weather did not. A crash
# halfway through would also mean starting over from the first record.

# --- Prompt Design ---

# Prompt Q1
SYSTEM_PROMPT_TWO_SENTENCES = (
    "You are writing a running recommendation for a daily weather summary app. "
    "You will receive weather conditions for a single day and a machine learning prediction "
    "about whether the day is good for running. "
    "Write exactly two sentences. "
    "The first sentence states the prediction: whether the day is good for running. "
    "The second sentence explains why, using the specific temperature, precipitation, and wind values. "
    "Do not use bullet points, headers, or phrases like 'Based on the data'."
)

# Validation change: the lesson's check splits the text on "." and rejects
# anything over two sentences. For this prompt I would require exactly two, so
# a one-sentence answer with no explanation is rejected too. Splitting on "."
# also miscounts decimals: "a high of 21.4 degrees" counts as two sentences, and
# the second sentence is the one full of numbers. When I tested this prompt, a
# correct two-sentence answer counted as 5 sentences with the "." split. I would
# split only where ., ! or ? is followed by a space, with
# re.split(r"(?<=[.!?])\s+", text.strip()), and check that the result has
# exactly 2 parts. I would also raise max_tokens from 100 to about 150 so the
# second sentence is not cut off.

# Prompt Q2
def call_with_retry(client, messages, max_retries=3):
    """Call the chat API, retrying on any exception. Returns None if every attempt fails.
   
     max_retries is the total number of attempts, so the default makes up to 3 calls 
    """
    for attempt in range(1, max_retries + 1):
        try:
            return client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=150,
            )
        except Exception as error:
            print(f"Attempt {attempt} of {max_retries} failed: {error}")
            if attempt < max_retries:
                time.sleep(2)
    return None

# I would wrap each OpenAI call in the enrichment loop with this. Rate limits
# (429), timeouts, and brief 500 errors usually clear up within seconds, so a
# short retry saves the record instead of storing "Recommendation unavailable."
# If it still returns None, the pipeline stores the fallback string and moves
# on, so one bad record never stops the whole run. The question asks to retry on
# any exception, but in production I would not retry errors that can never fix
# themselves, like a bad API key (401) or a malformed request (400), because
# retrying them only wastes time.

if __name__ == "__main__":
    load_dotenv()
    client = OpenAI()
    test_messages = [
        {"role": "system", "content": SYSTEM_PROMPT_TWO_SENTENCES},
        {"role": "user", "content":(
            "Date: 2023-04-15\n"
            "High: 21.4°C, Low: 9.8°C\n"
            "Precipitation: 0.0 mm\n"
            "Max wind speed: 12.6 km/h\n"
            "Model prediction: good for running (confidence: 91%)"

        )},
    ]
    response = call_with_retry(client, test_messages)
    if response is None:
        print("All attempts failed.")
    else:
        text = response.choices[0].message.content
        print(text)
        print("Sentences:", len(re.split(r"(?<=[.!?])\s+", text.strip())))

