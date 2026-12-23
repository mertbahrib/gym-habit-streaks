import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.patches import Patch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import DATA, FLAG_SHARE, MILESTONE, OUT, SEED, SIGNAL_LABELS
from style import CORAL, GREY, LIGHT, NAVY, SAND, footer, save, subtitle

LANDMARKS = [2, 4, 6]
FOCUS = 4
N_BOOT = 1000
FEATURES = ["active_days", "active_weeks", "weeks_since_last", "minutes_30", "female"]
TARGETS = {"streak break": ("streak_weeks", "streak_broken", 2), "8+ empty weeks": ("streak_weeks_g8", "streak_broken_g8", 8)}
rng = np.random.default_rng(SEED)

users = pd.read_csv(DATA / "users.csv", parse_dates=["start"])
users = users[users["gender"].isin(["male", "female"])]
daily = pd.read_csv(DATA / "daily_6w.csv", parse_dates=["date"])


def landmark_data(landmark, target):
    time_col, event_col, gap = TARGETS[target]
    already_seen = (users[event_col] == 1) & (users[time_col] <= landmark - gap)
    outcome_unknown = (users[event_col] == 0) & (users[time_col] < MILESTONE)
    base = users[~already_seen & ~outcome_unknown].copy()
    seen = daily[daily["week"] < landmark]
    feats = seen.groupby("user_id").agg(active_days=("date", "size"), active_weeks=("week", "nunique"),
                                        last_day=("date", "max"), minutes=("minutes", "sum"),
                                        last_week=("week", "max"))
    base = base.join(feats, on="user_id")
    window_end = base["start"] + pd.Timedelta(days=7 * landmark - 1)
    base["weeks_since_last"] = (window_end - base["last_day"]).dt.days / 7
    base["minutes_30"] = base["minutes"] / base["active_days"] / 30
    base["female"] = (base["gender"] == "female").astype(int)
    base["active_last_week"] = base["last_week"] == landmark - 1
    base["broke"] = ((base[event_col] == 1) & (base[time_col] <= MILESTONE)).astype(int)
    return base


def oof_risk(data, columns):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return cross_val_predict(model, data[columns], data["broke"], cv=folds, method="predict_proba")[:, 1]


def boot_auc(y, p):
    stats = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        stats.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(stats, [2.5, 97.5])


def evaluate(landmark, target, model, y, p):
    low, high = boot_auc(y, p)
    return {"landmark": landmark, "target": target, "model": model, "n": len(y), "event_rate": y.mean(),
            "auc": roc_auc_score(y, p), "auc_low": low, "auc_high": high, "brier": brier_score_loss(y, p)}


rows = []
focus = None
for target in TARGETS:
    for landmark in LANDMARKS:
        data = landmark_data(landmark, target)
        y = data["broke"].values
        for name, columns in [("Active days only", ["active_days"]), ("Full model", FEATURES)]:
            p = oof_risk(data, columns)
            rows.append(evaluate(landmark, target, name, y, p))
            if name == "Full model":
                keep = data["active_last_week"].values
                rows.append(evaluate(landmark, target, "Full model, active in the last week", y[keep], p[keep]))
            if landmark == FOCUS and name == "Full model" and target == "streak break":
                focus = data.assign(risk=p)

perf = pd.DataFrame(rows)
perf.to_csv(OUT / "early_warning_performance.csv", index=False)

logit = smf.logit("broke ~ " + " + ".join(FEATURES), data=focus).fit(disp=0)
odds = pd.DataFrame({"odds_ratio": np.exp(logit.params), "low": np.exp(logit.conf_int()[0]),
                     "high": np.exp(logit.conf_int()[1]), "p_value": logit.pvalues}).drop("Intercept")
odds["sd"] = focus[FEATURES].std()
odds.loc["female", "sd"] = 1
for col in ["odds_ratio", "low", "high"]:
    odds[col + "_sd"] = odds[col] ** odds["sd"]
odds.to_csv(OUT / "early_warning_odds_ratios_week4.csv")

focus["decile"] = pd.qcut(focus["risk"].rank(method="first"), 10, labels=range(1, 11))
deciles = focus.groupby("decile", observed=True).agg(predicted=("risk", "mean"), observed=("broke", "mean"),
                                                    n=("broke", "size"))
deciles.to_csv(OUT / "early_warning_deciles_week4.csv")
focus[["user_id", "risk", "broke"] + FEATURES].to_csv(DATA / "risk_week4.csv", index=False)

flagged = focus["risk"] >= focus["risk"].quantile(1 - FLAG_SHARE)
captured = focus.loc[flagged, "broke"].sum() / focus["broke"].sum()
precision = focus.loc[flagged, "broke"].mean()
base_rate = focus["broke"].mean()
fewest_days = focus["active_days"].rank(method="first") <= flagged.sum()
active = focus["active_last_week"]
targeting = pd.DataFrame([
    ["flagged_n", flagged.sum()],
    ["base_rate", base_rate],
    ["precision_model", precision],
    ["precision_fewest_active_days", focus.loc[fewest_days, "broke"].mean()],
    ["flagged_with_empty_last_week", (~active[flagged]).mean()],
    ["precision_model_active_last_week", focus.loc[flagged & active, "broke"].mean()],
], columns=["metric", "value"])
targeting.to_csv(OUT / "early_warning_targeting_week4.csv", index=False)
streak = perf[perf["target"] == "streak break"]

fig, ax = plt.subplots(figsize=(9, 5.2))
series = [("Active days only", -0.16, SAND, SAND), ("Full model", 0, NAVY, NAVY),
          ("Full model, active in the last week", 0.16, NAVY, "white")]
for name, offset, color, face in series:
    g = streak[streak["model"] == name]
    x = g["landmark"] + offset
    ax.vlines(x, g["auc_low"], g["auc_high"], color=color, lw=2.2)
    ax.scatter(x, g["auc"], s=80, color=face, edgecolor=color, lw=1.8, zorder=5, label=name)
for _, r in streak[streak["model"] == "Full model"].iterrows():
    ax.text(r["landmark"], r["auc_high"] + 0.012, f"{r['auc']:.2f}", ha="center", fontsize=9, color=NAVY)
ax.axhline(0.5, color=GREY, lw=0.9, ls=":")
ax.text(1.5, 0.51, "no better than chance", fontsize=8.5, color=GREY)
counts = streak[streak["model"] == "Full model"].set_index("landmark")["n"]
ax.set_xticks(LANDMARKS, [f"After {w} weeks\n(n = {n:,})" for w, n in counts.items()])
ax.set_xlim(1.4, 6.6)
ax.set_ylim(0.45, 0.9)
ax.set_ylabel("Out-of-fold AUC (95% bootstrap CI)")
ax.set_title("A simple logistic model ranks streak-break risk with AUC 0.75-0.78")
subtitle(ax, f"Predicting a broken streak by week {MILESTONE} · 5-fold cross-validation · "
             "hollow = only users active in their last observed week")
ax.legend(loc="upper right", fontsize=9)
footer(fig)
save(fig, "07_early_warning_auc.png")

fig, ax = plt.subplots(figsize=(9, 5.2))
pos = np.arange(1, 11)
bar_colors = [CORAL if d > 10 - FLAG_SHARE * 10 else NAVY for d in pos]
ax.bar(pos, deciles["observed"], color=bar_colors, width=0.72, alpha=0.9)
ax.scatter(pos, deciles["predicted"], marker="_", s=420, color="#2B2B2B", lw=2, zorder=5)
ax.axhline(base_rate, color=GREY, lw=0.9, ls=":")
ax.text(0.45, base_rate + 0.015, f"average {base_rate:.0%}", fontsize=8.5, color=GREY)
ax.text(6.2, 0.97, f"Top {FLAG_SHARE:.0%} by predicted risk:\n{precision:.0%} broke the streak (average {base_rate:.0%})\n"
                   f"they account for {captured:.0%} of all breaks",
        ha="center", va="top", fontsize=9.5, bbox=dict(boxstyle="round,pad=0.5", fc=LIGHT, ec="none"))
handles = [Patch(color=NAVY, alpha=0.9, label="Observed share, not flagged"),
           Patch(color=CORAL, alpha=0.9, label=f"Observed share, flagged (top {FLAG_SHARE:.0%})"),
           plt.Line2D([], [], color="#2B2B2B", lw=2, label="Mean predicted risk")]
ax.legend(handles=handles, loc="upper left", fontsize=9)
ax.set_xticks(pos, [str(d) for d in pos])
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xlabel(f"Predicted risk decile after the first {FOCUS} weeks (1 = lowest)")
ax.set_ylabel(f"Broke the streak by week {MILESTONE}")
top_vs_bottom = deciles["observed"].iloc[-1] / deciles["observed"].iloc[0]
ax.set_title(f"The riskiest tenth broke the streak {top_vs_bottom:.0f} times as often as the safest tenth")
subtitle(ax, f"Out-of-fold predictions, n = {len(focus):,} · bars = observed, black ticks = predicted (calibration check)")
footer(fig)
save(fig, "08_risk_deciles.png")

odds = odds.sort_values("odds_ratio_sd")
fig, ax = plt.subplots(figsize=(9, 4.6))
y_pos = np.arange(len(odds))
point_colors = [CORAL if lo > 1 else NAVY if hi < 1 else GREY for lo, hi in zip(odds["low_sd"], odds["high_sd"])]
ax.hlines(y_pos, odds["low_sd"], odds["high_sd"], color=point_colors, lw=2.5)
ax.scatter(odds["odds_ratio_sd"], y_pos, s=80, color=point_colors, edgecolor="white", lw=1.5, zorder=5)
for yi, (orr, hi, p) in enumerate(zip(odds["odds_ratio_sd"], odds["high_sd"], odds["p_value"])):
    p_text = "p < 0.001" if p < 0.001 else f"p = {p:.2f}"
    ax.text(max(hi, 1) * 1.05, yi, f"{orr:.2f}  ({p_text})", va="center", fontsize=9)
ax.axvline(1, color=GREY, lw=1)
ax.set_xscale("log")
ax.set_xticks([0.5, 1, 2, 4])
ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:g}"))
ax.xaxis.set_minor_formatter(mtick.NullFormatter())
ax.set_xlim(0.4, 4)
ax.set_yticks(y_pos, [SIGNAL_LABELS[i] for i in odds.index])
ax.grid(axis="x", color="#E6E6E6")
ax.grid(axis="y", visible=False)
ax.set_xlabel(f"Odds ratio for breaking the streak by week {MILESTONE} (log scale, 95% CI)")
ax.set_title("Few active days and a recent gap are the two clear warning signs")
subtitle(ax, f"Logistic regression after {FOCUS} weeks, odds ratio per standard deviation · coral = higher risk, "
             "navy = lower, grey = CI includes 1")
footer(fig)
save(fig, "09_warning_signs.png")

print(perf.round(3).to_string(index=False))
print(odds.round(3).to_string())
print(targeting.round(3).to_string(index=False))
print(deciles.round(3).to_string())
print(f"weeks_since_last at week {FOCUS}: min {focus['weeks_since_last'].min():.2f}, max {focus['weeks_since_last'].max():.2f}")
print(f"Flag top {FLAG_SHARE:.0%}: holds {captured:.1%} of breaks, precision {precision:.1%}, base rate {base_rate:.1%}")
