import gzip
import re
from pathlib import Path

import pandas as pd

DATA = Path("data")
RAW = DATA / "endomondoMeta.json.gz"
OUT = DATA / "workouts.csv"

PATTERNS = {
    "user_id": re.compile(r"'userId': (\d+)"),
    "workout_id": re.compile(r"'id': (\d+)"),
    "sport": re.compile(r"'sport': '([^']*)'"),
    "gender": re.compile(r"'gender': '([^']*)'"),
    "duration_s": re.compile(r"'duration': ([\d.]+)"),
    "distance_km": re.compile(r"'distance': ([\d.]+)"),
    "calories": re.compile(r"'calories': ([\d.]+)"),
    "start_utc": re.compile(r"'timestamp': \['([^']+)'"),
}


def parse_line(line):
    row = {}
    for name, pattern in PATTERNS.items():
        match = pattern.search(line)
        row[name] = match.group(1) if match else None
    return row


rows = []
with gzip.open(RAW, "rt", encoding="utf-8") as f:
    for line in f:
        rows.append(parse_line(line))

df = pd.DataFrame(rows)
df["user_id"] = pd.to_numeric(df["user_id"], errors="coerce").astype("Int64")
df["workout_id"] = pd.to_numeric(df["workout_id"], errors="coerce").astype("Int64")
for col in ["duration_s", "distance_km", "calories"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df["start_utc"] = pd.to_datetime(df["start_utc"], utc=True, errors="coerce")

n_raw = len(df)
df = df.dropna(subset=["user_id", "workout_id", "start_utc"])
df = df.drop_duplicates(subset="workout_id")
df = df.sort_values(["user_id", "start_utc"]).reset_index(drop=True)

df.to_csv(OUT, index=False)

print(f"Raw records:        {n_raw:,}")
print(f"Parsed workouts:    {len(df):,}")
print(f"Users:              {df['user_id'].nunique():,}")
print(f"Date range (UTC):   {df['start_utc'].min()}  to  {df['start_utc'].max()}")
print(df["sport"].value_counts().head(10).to_string())
print(df["gender"].value_counts(dropna=False).to_string())
