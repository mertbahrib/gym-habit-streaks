import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

from common import DATA, MAC_POINTS, OUT, km_curve
from style import CORAL, GREY, MAC, NAVY, SAND, TEAL, footer, save, subtitle

HORIZON = 52
BLOCKS = [(1, 1), (2, 6), (7, 12), (13, 26), (27, 52)]
MAC_EDGE = "#B8893B"

users = pd.read_csv(DATA / "users.csv")
time = users["streak_weeks"].values
event = users["streak_broken"].values

sf = SurvfuncRight(time, event)


curve = km_curve(sf, HORIZON)
median_weeks = sf.quantile(0.5)

weeks = np.arange(1, HORIZON + 1)
at_risk = np.array([(time >= w).sum() for w in weeks])
breaks = np.array([((time == w) & (event == 1)).sum() for w in weeks])
hazard = pd.DataFrame({"week": weeks, "at_risk": at_risk, "breaks": breaks, "hazard": breaks / at_risk})

blocks = pd.DataFrame([{"weeks": f"{a}" if a == b else f"{a}-{b}", "first": a, "last": b,
                        "breaks": hazard.loc[hazard["week"].between(a, b), "breaks"].sum(),
                        "at_risk_weeks": hazard.loc[hazard["week"].between(a, b), "at_risk"].sum()}
                       for a, b in BLOCKS])
blocks["weekly_risk"] = blocks["breaks"] / blocks["at_risk_weeks"]

summary = curve[curve["week"].isin([6, 17, 26, 52])].copy()
summary["mac_benchmark"] = summary["week"].map(MAC_POINTS)
summary.to_csv(OUT / "survival_summary.csv", index=False)
hazard.to_csv(OUT / "weekly_hazard.csv", index=False)
curve.to_csv(OUT / "survival_curve.csv", index=False)
blocks.to_csv(OUT / "weekly_hazard_blocks.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5.2))
ax.fill_between(curve["week"], curve["lower"], curve["upper"], step="post", color=NAVY, alpha=0.15, lw=0)
ax.step(curve["week"], curve["survival"], where="post", color=NAVY, lw=2.4, label="Endomondo users (Kaplan-Meier, 95% CI)")
for week, value in MAC_POINTS.items():
    ax.scatter(week, value, s=90, marker="D", facecolor="white", edgecolor=MAC_EDGE, lw=2, zorder=5)
    ours = curve.loc[curve["week"] == week, "survival"].iloc[0]
    ax.annotate(f"Week {week}\nEndomondo {ours:.0%}\nMACFit ≈{value:.0%}",
                xy=(week, ours), xytext=(week + 3, ours + (0.12 if week < 10 else 0.2)), fontsize=9, color="#333333",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
ax.scatter([], [], s=70, marker="D", facecolor="white", edgecolor=MAC_EDGE, lw=2, label="MACFit gym members (approx., as reported)")
ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
ax.axvline(median_weeks, color=GREY, lw=0.8, ls=":")
ax.text(median_weeks + 0.6, 0.93, f"median streak\n{median_weeks:.0f} weeks", fontsize=8.5, color=GREY)
ax.set_xlim(0, HORIZON)
ax.set_ylim(0, 1.02)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xticks([0, 6, 12, 17, 26, 39, 52])
ax.set_xlabel("Weeks since first workout")
ax.set_ylabel("Share still on an unbroken streak")
ax.set_title("Half of the users had broken their first streak by week 8")
subtitle(ax, f"Streak = an active day every week, one empty week allowed; two empty weeks end it · n = {len(users):,} users")
ax.legend(loc="upper right", fontsize=9)
footer(fig, MAC)
save(fig, "01_streak_survival.png")

fig, ax = plt.subplots(figsize=(9, 4.6))
ax.bar(hazard["week"], hazard["hazard"], color=NAVY, width=0.8, alpha=0.75)
for _, b in blocks.iterrows():
    ax.hlines(b["weekly_risk"], b["first"] - 0.45, b["last"] + 0.45, color=CORAL, lw=2.4)
    top = hazard.loc[hazard["week"].between(b["first"], b["last"]), "hazard"].max()
    ax.text((b["first"] + b["last"]) / 2, top + 0.006, f"{b['weekly_risk']:.1%}", ha="center", fontsize=9, color=CORAL)
ax.set_xlim(0.3, HORIZON + 0.7)
ax.set_ylim(0, 0.27)
ax.set_xticks([1, 6, 12, 17, 26, 39, 52])
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
ax.set_xlabel("Weeks since first workout (week 0 = first week)")
ax.set_ylabel("Streaks ending this week\n(among those still going)")
ax.set_title("Streaks are most likely to end in the first weeks")
subtitle(ax, "Weekly hazard of the first of two empty weeks · coral lines = pooled rate for weeks 1, 2-6, 7-12, 13-26, 27-52")
footer(fig)
save(fig, "02_weekly_hazard.png")

palette = {"Running": NAVY, "Cycling": TEAL, "Walking & hiking": SAND, "Other": GREY}
fig, ax = plt.subplots(figsize=(9, 5))
for sport, color in palette.items():
    g = users[users["main_sport"] == sport]
    c = km_curve(SurvfuncRight(g["streak_weeks"].values, g["streak_broken"].values), HORIZON)
    ax.step(c["week"], c["survival"], where="post", color=color, lw=2.2, label=f"{sport} (n = {len(g):,})")
time_52 = np.minimum(time, HORIZON)
event_52 = ((event == 1) & (time <= HORIZON)).astype(int)
chi2, p_sport = survdiff(time_52, event_52, users["main_sport"].values)
ax.set_xlim(0, HORIZON)
ax.set_ylim(0, 1.02)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xticks([0, 6, 12, 17, 26, 39, 52])
ax.set_xlabel("Weeks since first workout")
ax.set_ylabel("Share still on an unbroken streak")
ax.set_title(f"No clear difference in streak survival by main activity (p = {p_sport:.2f})")
subtitle(ax, f"Kaplan-Meier by main activity in weeks 0-5 · log-rank test over weeks 0-52: χ² = {chi2:.1f}, p = {p_sport:.2f}")
ax.legend(loc="upper right", fontsize=9.5)
footer(fig)
save(fig, "03_survival_by_activity.png")

print(f"Users: {len(users):,} | breaks: {event.sum():,} | censored: {(1 - event).sum():,}")
print(f"Median streak: {median_weeks:.0f} weeks")
print(summary.round(3).to_string(index=False))
print(blocks.round(3).to_string(index=False))
print(f"Log-rank by main activity, weeks 0-52: chi2 = {chi2:.2f}, p = {p_sport:.3g}")
print(hazard.head(10).round(3).to_string(index=False))
