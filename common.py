from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
OUT = Path("outputs")
FIG = Path("figures")
TAB = Path("tableau")
for folder in (DATA, OUT, FIG, TAB):
    folder.mkdir(exist_ok=True)

END = pd.Timestamp("2016-01-01")
EARLY_WEEKS = 6
MILESTONE = 17
MAC_RULE = 9
MAC_POINTS = {6: 0.50, 17: 0.20}
FLAG_SHARE = 0.3
PER = 1000
SEED = 2026

SIGNAL_LABELS = {
    "active_days": "+1 active day",
    "active_weeks": "+1 active week",
    "weeks_since_last": "+1 week since last workout",
    "minutes_30": "+30 min per active day",
    "female": "Female vs male",
}


def km_curve(sf, horizon):
    weeks = np.arange(0, horizon + 1)
    idx = np.searchsorted(sf.surv_times, weeks, side="right") - 1
    s = np.where(idx >= 0, sf.surv_prob[np.clip(idx, 0, None)], 1.0)
    se = np.where(idx >= 0, sf.surv_prob_se[np.clip(idx, 0, None)], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        theta = np.log(-np.log(s))
        se_theta = se / (s * np.abs(np.log(s)))
        lower = np.exp(-np.exp(theta + 1.96 * se_theta))
        upper = np.exp(-np.exp(theta - 1.96 * se_theta))
    lower = np.where(s >= 1, 1.0, lower)
    upper = np.where(s >= 1, 1.0, upper)
    return pd.DataFrame({"week": weeks, "survival": s, "lower": lower, "upper": upper})
