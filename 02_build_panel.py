import numpy as np
import pandas as pd

from common import DATA, EARLY_WEEKS, END

MIN_DURATION_S = 5 * 60
MAX_DURATION_S = 12 * 60 * 60
ISOLATED_GAP_DAYS = 365
GAPS = [2, 3, 4, 8]

SPORT_GROUPS = {
    "run": "Running",
    "bike": "Cycling",
    "mountain bike": "Cycling",
    "indoor cycling": "Cycling",
    "walk": "Walking & hiking",
    "hiking": "Walking & hiking",
}

df = pd.read_csv(DATA / "workouts.csv", parse_dates=["start_utc"])
df["date"] = df["start_utc"].dt.tz_localize(None).dt.normalize()

n0 = len(df)
df = df[(df["date"] >= "2008-01-01") & (df["date"] < END)]
n1 = len(df)
df = df[df["sport"] != "bike (transport)"]
n2 = len(df)
df = df[df["duration_s"].between(MIN_DURATION_S, MAX_DURATION_S)]
n3 = len(df)
df = df.drop_duplicates(subset=["user_id", "start_utc"])
n4 = len(df)


def drop_isolated_start(dates):
    dates = np.sort(dates)
    i = 0
    while i < len(dates) - 1 and (dates[i + 1] - dates[i]) / np.timedelta64(1, "D") > ISOLATED_GAP_DAYS:
        i += 1
    return dates[i]


starts = df.groupby("user_id")["date"].apply(lambda s: drop_isolated_start(s.values)).rename("start")
df = df.join(starts, on="user_id")
df = df[df["date"] >= df["start"]]
n5 = len(df)

df["week"] = (df["date"] - df["start"]).dt.days // 7
df["sport_group"] = df["sport"].map(SPORT_GROUPS).fillna("Other")


def first_gap(active, gap):
    n_weeks = len(active)
    for s in range(1, n_weeks - gap + 1):
        if not active[s:s + gap].any():
            return s, 1
    return max(n_weeks - gap, 0), 0


rows = []
for user_id, g in df.groupby("user_id"):
    start = g["start"].iloc[0]
    n_weeks = (END - start).days // 7
    active = np.zeros(n_weeks, dtype=bool)
    active[g.loc[g["week"] < n_weeks, "week"].unique()] = True
    early = g[g["week"] < EARLY_WEEKS]
    row = {
        "user_id": user_id,
        "gender": g["gender"].mode().iloc[0],
        "main_sport": early["sport_group"].mode().iloc[0],
        "start": start,
        "last_active": g["date"].max(),
        "n_weeks_observed": n_weeks,
        "active_days_6w": early["date"].nunique(),
        "active_weeks_6w": early["week"].nunique(),
        "workouts_6w": len(early),
        "minutes_6w": early["duration_s"].sum() / 60,
        "total_active_days": g["date"].nunique(),
    }
    for gap in GAPS:
        time, event = first_gap(active, gap)
        suffix = "" if gap == 2 else f"_g{gap}"
        row["streak_weeks" + suffix] = time
        row["streak_broken" + suffix] = event
    row["active_days_after_break"] = g.loc[g["week"] >= row["streak_weeks"] + 2, "date"].nunique()
    rows.append(row)

users = pd.DataFrame(rows)
users.to_csv(DATA / "users.csv", index=False)

daily = (df[df["week"] < EARLY_WEEKS]
         .groupby(["user_id", "date"])
         .agg(week=("week", "first"), minutes=("duration_s", "sum"), workouts=("sport", "size"))
         .reset_index())
daily["minutes"] = daily["minutes"] / 60
daily.to_csv(DATA / "daily_6w.csv", index=False)

broken = users[users["streak_broken"] == 1]
early_break = broken[broken["streak_weeks"] <= 17]
last_month = users["last_active"] >= END - pd.Timedelta(days=31)

print(f"Workouts in raw file:              {n0:,}")
print(f"After date window 2008-2015:       {n1:,}")
print(f"After removing bike commutes:      {n2:,}")
print(f"After 5 min - 12 h duration rule:  {n3:,}")
print(f"After removing duplicate starts:   {n4:,}")
print(f"After isolated-start rule:         {n5:,}")
print(f"Users:                             {len(users):,}")
print(f"Streaks broken (events):           {users['streak_broken'].sum():,}")
print(f"Streaks censored:                  {(1 - users['streak_broken']).sum():,}")
print(f"Broken streaks followed by more workouts:      {(broken['active_days_after_break'] > 0).mean():.1%}")
print(f"  median active days after the break:          {broken['active_days_after_break'].median():.0f}")
print(f"Broken by week 17 and came back later:         {(early_break['active_days_after_break'] > 0).mean():.1%} of {len(early_break):,}")
print(f"Users whose last workout is in Dec 2015:       {last_month.mean():.1%}")
print(f"Median clean workouts per user:                {df.groupby('user_id').size().median():.0f}")
print(users[["n_weeks_observed", "streak_weeks", "active_days_6w", "active_weeks_6w"]].describe().round(1).to_string())
print(users["main_sport"].value_counts().to_string())
print(users["gender"].value_counts().to_string())
