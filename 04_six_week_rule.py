import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff
from statsmodels.stats.proportion import proportion_confint

from common import DATA, EARLY_WEEKS, MAC_RULE, MILESTONE, OUT, SEED, km_curve
from style import CORAL, GREY, LIGHT, NAVY, SAND, footer, save, subtitle

LANDMARK = EARLY_WEEKS
MAX_DAYS = 42
N_BOOT = 2000
WINDOWS = [(0, 6, "weeks 7-12"), (6, 20, "weeks 13-26"), (20, np.inf, "week 27+")]
COVARIATES = "female + C(main_sport, Treatment('Running'))"
rng = np.random.default_rng(SEED)

all_users = pd.read_csv(DATA / "users.csv")
users = all_users[all_users["gender"].isin(["male", "female"])].copy()
users["female"] = (users["gender"] == "female").astype(int)

known_at_6 = (users["streak_weeks"] > LANDMARK) | (users["streak_broken"] == 1)
rep = users[known_at_6].copy()
rep["survived_6"] = (rep["streak_weeks"] > LANDMARK).astype(int)


def ecdf(values):
    counts = np.bincount(values, minlength=MAX_DAYS + 1)
    return np.cumsum(counts) / counts.sum()


def cdf_gap(days, survived):
    return ecdf(days[survived == 0]) - ecdf(days[survived == 1])


def cox_hr(data, term, covariates=COVARIATES):
    fit = PHReg.from_formula(f"time_after ~ {term} + {covariates}", data=data,
                             status=data["event"].values, ties="efron").fit()
    i = fit.model.exog_names.index(term)
    low, high = np.exp(fit.conf_int()[i])
    return np.exp(fit.params[i]), low, high, fit.pvalues[i]


def landmark_set(data, time_col, event_col):
    lm = data[data[time_col] > LANDMARK].copy()
    lm["time_after"] = lm[time_col] - LANDMARK
    lm["event"] = lm[event_col]
    lm["meets_rule"] = (lm["active_days_6w"] >= MAC_RULE).astype(int)
    return lm


days = rep["active_days_6w"].values
survived = rep["survived_6"].values
gap = cdf_gap(days, survived)
threshold = int(np.argmax(gap)) + 1
max_gap = gap.max()

boot = []
for _ in range(N_BOOT):
    idx = rng.integers(0, len(rep), len(rep))
    boot.append(int(np.argmax(cdf_gap(days[idx], survived[idx]))) + 1)
boot = pd.Series(boot)
ci_low, ci_high = boot.quantile([0.025, 0.975])

u_stat, p_mw = mannwhitneyu(days[survived == 1], days[survived == 0], alternative="greater")
auc = u_stat / ((survived == 1).sum() * (survived == 0).sum())

lm = landmark_set(users, "streak_weeks", "streak_broken")
chi2_lm, p_lm = survdiff(lm["time_after"].values, lm["event"].values, lm["meets_rule"].values)
hr, hr_low, hr_high, p_hr = cox_hr(lm, "meets_rule")
hr_day, hr_day_low, hr_day_high, _ = cox_hr(lm, "active_days_6w")
hr_extra, _, _, p_extra = cox_hr(lm, "meets_rule", "active_days_6w + " + COVARIATES)

pieces = []
for a, b, name in WINDOWS:
    part = lm[lm["time_after"] > a].copy()
    part["event"] = ((part["event"] == 1) & (part["time_after"] <= b)).astype(int)
    part["time_after"] = np.minimum(part["time_after"], b) - a
    h, low, high, p = cox_hr(part, "meets_rule")
    d, d_low, d_high, d_p = cox_hr(part, "active_days_6w")
    pieces.append({"window": name, "n": len(part), "events": part["event"].sum(),
                   "events_below_rule": part.loc[part["meets_rule"] == 0, "event"].sum(),
                   "hr": h, "low": low, "high": high, "p": p,
                   "hr_per_day": d, "low_per_day": d_low, "high_per_day": d_high, "p_per_day": d_p})
pieces = pd.DataFrame(pieces)

sensitivity = []
for gap_weeks in [2, 3, 4]:
    suffix = "" if gap_weeks == 2 else f"_g{gap_weeks}"
    sf = SurvfuncRight(all_users["streak_weeks" + suffix].values, all_users["streak_broken" + suffix].values)
    c = km_curve(sf, MILESTONE)
    h, low, high, _ = cox_hr(landmark_set(users, "streak_weeks" + suffix, "streak_broken" + suffix), "meets_rule")
    sensitivity.append({"empty_weeks_to_break": gap_weeks, "median_streak": sf.quantile(0.5),
                        "on_streak_week6": c["survival"].iloc[6], "on_streak_week17": c["survival"].iloc[MILESTONE],
                        "landmark_hr": h, "hr_low": low, "hr_high": high})
sensitivity = pd.DataFrame(sensitivity)

known_at_17 = (lm["streak_weeks"] > MILESTONE) | (lm["event"] == 1)
dr = lm[known_at_17].copy()
dr["reached_17"] = (dr["streak_weeks"] > MILESTONE).astype(int)
bins = [0, 5, 8, 11, 14, 17, 23, MAX_DAYS]
labels = ["1-5", "6-8", "9-11", "12-14", "15-17", "18-23", "24+"]
dr["band"] = pd.cut(dr["active_days_6w"], bins=bins, labels=labels)
dose = dr.groupby("band", observed=False).agg(sum=("reached_17", "sum"), count=("reached_17", "size"),
                                              mean_days=("active_days_6w", "mean"))
dose["rate"] = dose["sum"] / dose["count"]
dose["low"], dose["high"] = proportion_confint(dose["sum"], dose["count"], method="wilson")

linear = smf.glm("reached_17 ~ active_days_6w", data=dr, family=sm.families.Binomial()).fit()
spline = smf.glm("reached_17 ~ bs(active_days_6w, df=4)", data=dr, family=sm.families.Binomial()).fit()
or_day = np.exp(linear.params["active_days_6w"])
or_day_low, or_day_high = np.exp(linear.conf_int().loc["active_days_6w"])
grid = pd.DataFrame({"active_days_6w": np.arange(dr["active_days_6w"].min(), int(dr["active_days_6w"].quantile(0.98)) + 1)})
fitted = linear.get_prediction(grid).summary_frame()
fitted["active_days_6w"] = grid["active_days_6w"]

results = pd.DataFrame([
    ["users_analysed", len(users)],
    ["cdf_threshold_active_days", threshold],
    ["cdf_threshold_ci_low", ci_low],
    ["cdf_threshold_ci_high", ci_high],
    ["cdf_max_gap", max_gap],
    ["auc_active_days_6w", auc],
    ["landmark_n", len(lm)],
    ["landmark_below_rule_n", (lm["meets_rule"] == 0).sum()],
    ["landmark_logrank_chi2", chi2_lm],
    ["landmark_logrank_p", p_lm],
    ["hr_meets_rule", hr],
    ["hr_meets_rule_ci_low", hr_low],
    ["hr_meets_rule_ci_high", hr_high],
    ["hr_meets_rule_p", p_hr],
    ["hr_per_active_day", hr_day],
    ["hr_per_active_day_ci_low", hr_day_low],
    ["hr_per_active_day_ci_high", hr_day_high],
    ["hr_meets_rule_given_days", hr_extra],
    ["hr_meets_rule_given_days_p", p_extra],
    ["milestone_n", len(dr)],
    ["or_week17_per_active_day", or_day],
    ["or_week17_per_active_day_ci_low", or_day_low],
    ["or_week17_per_active_day_ci_high", or_day_high],
    ["aic_linear", linear.aic],
    ["aic_spline", spline.aic],
], columns=["metric", "value"])
results.to_csv(OUT / "six_week_rule_results.csv", index=False)
dose.to_csv(OUT / "dose_response_week17.csv")
fitted.to_csv(OUT / "dose_response_fit.csv", index=False)
pieces.to_csv(OUT / "landmark_hr_by_window.csv", index=False)
sensitivity.to_csv(OUT / "streak_definition_sensitivity.csv", index=False)

x = np.arange(MAX_DAYS + 1)
f_short = ecdf(days[survived == 0])
f_long = ecdf(days[survived == 1])
k = threshold - 1
cut = k + 0.5
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.axvline(MAC_RULE - 0.5, color=SAND, lw=6, alpha=0.5, zorder=0)
ax.text(MAC_RULE - 1.1, 0.42, "MACFit rule:\n9 visits", fontsize=8.5, color="#8A6D2B", ha="right")
ax.step(x, f_short, where="post", color=CORAL, lw=2.4, label=f"Streak lasted 6 weeks or less (n = {(survived == 0).sum():,})")
ax.step(x, f_long, where="post", color=NAVY, lw=2.4, label=f"Streak lasted more than 6 weeks (n = {(survived == 1).sum():,})")
ax.vlines(cut, f_long[k], f_short[k], color=GREY, lw=1.2, ls="--")
ax.annotate(f"Largest gap {max_gap:.0%} between ≤{k} and ≥{threshold} days\n"
            f"≥9 and ≥11 give almost the same gap\nbootstrap 95% range {ci_low:.0f}-{ci_high:.0f} days",
            xy=(cut, (f_long[k] + f_short[k]) / 2), xytext=(cut + 11, 0.1), fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.5", fc=LIGHT, ec="none"),
            arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
ax.set_xlim(0, MAX_DAYS)
ax.set_ylim(0, 1.02)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xlabel("Active days in weeks 0-5")
ax.set_ylabel("Cumulative share of users")
ax.set_title("The MACFit method lands on 9-11 active days here too")
subtitle(ax, "Cumulative distributions of early activity; the threshold is where the two curves are furthest apart")
ax.legend(loc="center right", fontsize=9)
footer(fig)
save(fig, "04_threshold_replication.png")

fig, ax = plt.subplots(figsize=(9, 5.2))
ax.axvspan(MAC_RULE - 0.5, grid["active_days_6w"].max() + 0.5, color=SAND, alpha=0.18, lw=0)
ax.text(MAC_RULE, 0.97, "meets the MACFit rule (≥9)", fontsize=8.5, color="#8A6D2B", va="top")
ax.fill_between(fitted["active_days_6w"], fitted["mean_ci_lower"], fitted["mean_ci_upper"], color=NAVY, alpha=0.15, lw=0)
ax.plot(fitted["active_days_6w"], fitted["mean"], color=NAVY, lw=2.4, label="Logistic fit, linear in active days (95% CI)")
shown = dose[dose["mean_days"] <= grid["active_days_6w"].max()]
ax.vlines(shown["mean_days"], shown["low"], shown["high"], color=GREY, lw=1.6)
ax.scatter(shown["mean_days"], shown["rate"], s=36, color="white", edgecolor="#333333", lw=1.4, zorder=5,
           label="Observed share in bands of active days (Wilson CI)")
for _, b in shown.iterrows():
    ax.text(b["mean_days"], b["low"] - 0.035, f"n={b['count']:.0f}", ha="center", va="top", fontsize=8, color=GREY)
ax.set_xlim(0.5, grid["active_days_6w"].max() + 0.5)
ax.set_ylim(0, 1.02)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xlabel("Active days in weeks 0-5")
ax.set_ylabel(f"Still on streak at week {MILESTONE}")
ax.set_title("More early activity, longer streaks, but no clear cutoff")
subtitle(ax, f"Users still on streak after week {LANDMARK} (n = {len(dr):,}) · "
             f"odds ratio per active day {or_day:.2f} ({or_day_low:.2f}-{or_day_high:.2f}) · "
             f"a spline fits no better (AIC {spline.aic:.0f} vs {linear.aic:.0f})")
ax.legend(loc="lower right", fontsize=9)
footer(fig)
save(fig, "05_dose_response.png")

ticks = [6, 12, 17, 26, 39, 52]
fig, ax = plt.subplots(figsize=(9, 5.6))
groups = [(1, NAVY, f"≥{MAC_RULE} active days in weeks 0-5"), (0, CORAL, f"<{MAC_RULE} active days in weeks 0-5")]
for row, (flag, color, name) in enumerate(groups):
    g = lm[lm["meets_rule"] == flag]
    c = km_curve(SurvfuncRight(g["time_after"].values, g["event"].values), 52 - LANDMARK)
    ax.fill_between(c["week"] + LANDMARK, c["lower"], c["upper"], step="post", color=color, alpha=0.12, lw=0)
    ax.step(c["week"] + LANDMARK, c["survival"], where="post", color=color, lw=2.4, label=f"{name} (n = {len(g):,})")
    for t in ticks:
        ax.text(t, -0.2 - 0.06 * row, f"{(g['time_after'] >= t - LANDMARK).sum():,}", transform=ax.get_xaxis_transform(),
                ha="center", fontsize=8.5, color=color)
ax.text(LANDMARK - 1.2, -0.2, "at risk", transform=ax.get_xaxis_transform(), ha="right", fontsize=8.5, color=GREY)
box = "\n".join(f"{r['window']}: {r['hr_per_day']:.3f} ({r['low_per_day']:.3f}-{r['high_per_day']:.3f})" for _, r in pieces.iterrows())
ax.text(0.98, 0.97, f"Cox hazard ratios, adjusted for gender and activity\n≥9 vs <9 days: {hr:.2f} ({hr_low:.2f}-{hr_high:.2f})\n\nPer extra active day\n{box}",
        transform=ax.transAxes, ha="right", va="top", fontsize=9, bbox=dict(boxstyle="round,pad=0.5", fc=LIGHT, ec="none"))
ax.set_xlim(LANDMARK, 52)
ax.set_ylim(0, 1.02)
ax.set_xticks(ticks)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xlabel("Weeks since first workout")
ax.set_ylabel(f"Still on streak (given on streak after week {LANDMARK})")
ax.set_title("Users who met the rule kept their streaks going longer")
subtitle(ax, f"Landmark analysis: only users whose streak was still going after week {LANDMARK} · log-rank p = {p_lm:.4f}")
ax.legend(loc="lower left", fontsize=9)
footer(fig)
fig.subplots_adjust(bottom=0.2)
save(fig, "06_landmark_km.png")

print(results.round(4).to_string(index=False))
print("Bootstrap distribution of the CDF threshold:")
print(boot.value_counts(normalize=True).sort_index().round(3).to_string())
print("Gap at 9 / 10 / 11 days:", " / ".join(f"{gap[d - 1]:.3f}" for d in [9, 10, 11]))
print(pieces.round(3).to_string(index=False))
print(sensitivity.round(3).to_string(index=False))
print(dose.round(3).to_string())
