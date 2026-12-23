import numpy as np
import pandas as pd

from common import DATA, FLAG_SHARE, OUT, SIGNAL_LABELS, TAB

curve = pd.read_csv(OUT / "survival_curve.csv")
hazard = pd.read_csv(OUT / "weekly_hazard.csv")
survival = curve.merge(hazard, on="week", how="left")
survival["hazard"] = survival["hazard"].fillna(0)
survival["period"] = np.where(survival["week"] <= 1, "Week 1", "Week 2+")
survival.to_csv(TAB / "survival.csv", index=False)

dose = pd.read_csv(OUT / "dose_response_week17.csv").rename(columns={"count": "n", "sum": "reached"})
dose["band_order"] = range(1, len(dose) + 1)
dose["meets_mac_rule"] = np.where(dose["band"].isin(["1-5", "6-8"]), "Under 9", "9+ active days")
dose.to_csv(TAB / "dose_response.csv", index=False)

deciles = pd.read_csv(OUT / "early_warning_deciles_week4.csv")
deciles["group"] = np.where(deciles["decile"] > 10 - FLAG_SHARE * 10, f"Flagged (top {FLAG_SHARE:.0%})", "Not flagged")
deciles.to_csv(TAB / "risk_deciles.csv", index=False)

roi = pd.read_csv(OUT / "roi_targeting_curve.csv")
targeted = roi[["share_contacted", "contacts_per_1000", "breaks_reached_model_per_1000"]].rename(
    columns={"breaks_reached_model_per_1000": "breaks_reached_per_1000"}).assign(strategy="Riskiest first (model)")
random = roi[["share_contacted", "contacts_per_1000", "breaks_reached_random_per_1000"]].rename(
    columns={"breaks_reached_random_per_1000": "breaks_reached_per_1000"}).assign(strategy="At random")
pd.concat([targeted, random]).to_csv(TAB / "roi_curve.csv", index=False)

odds = pd.read_csv(OUT / "early_warning_odds_ratios_week4.csv", index_col=0)
odds = odds[["odds_ratio_sd", "low_sd", "high_sd", "p_value"]].rename(columns=lambda c: c.removesuffix("_sd"))
odds["signal"] = odds.index.map(SIGNAL_LABELS)
odds["direction"] = np.where(odds["low"] > 1, "Raises risk", np.where(odds["high"] < 1, "Lowers risk", "CI includes 1"))
odds.to_csv(TAB / "warning_signs.csv", index=False)

users = pd.read_csv(DATA / "users.csv")
broken = users[users["streak_broken"] == 1]
rule = pd.read_csv(OUT / "six_week_rule_results.csv").set_index("metric")["value"]
perf = pd.read_csv(OUT / "early_warning_performance.csv").query("landmark == 4 and target == 'streak break'").set_index("model")
roi_summary = pd.read_csv(OUT / "roi_summary.csv").set_index("metric")["value"]
kpis = pd.DataFrame([{
    "users": len(users),
    "median_streak_weeks": int(curve.loc[curve["survival"] <= 0.5, "week"].iloc[0]),
    "on_streak_week6": curve.loc[curve["week"] == 6, "survival"].iloc[0],
    "on_streak_week17": curve.loc[curve["week"] == 17, "survival"].iloc[0],
    "week1_break_risk": hazard.loc[hazard["week"] == 1, "hazard"].iloc[0],
    "returned_after_break": (broken["active_days_after_break"] > 0).mean(),
    "hr_meets_rule": rule["hr_meets_rule"],
    "auc_week4": perf.loc["Full model", "auc"],
    "auc_week4_active_last_week": perf.loc["Full model, active in the last week", "auc"],
    "precision_top30": roi_summary["precision"],
}])
kpis.to_csv(TAB / "kpis.csv", index=False)

for f in sorted(TAB.glob("*.csv")):
    print(f.name, len(pd.read_csv(f)))
print(kpis.round(3).T.to_string())
