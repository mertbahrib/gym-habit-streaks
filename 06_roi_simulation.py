import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from common import DATA, FLAG_SHARE, OUT, PER, SEED
from style import CORAL, GREY, LIGHT, NAVY, SAND, footer, save, subtitle

VALUE_MONTHS = 21.9 - 11.4
COST_SHARE = 0.5
UPLIFT = 0.10
N_BOOT = 500
rng = np.random.default_rng(SEED)

scores = pd.read_csv(DATA / "risk_week4.csv")
n = len(scores)
base_rate = scores["broke"].mean()
shares = np.round(np.linspace(0, 1, 101), 2)
contacted = np.round(shares * n).astype(int)


def reached(broke_by_risk):
    return np.concatenate([[0], np.cumsum(broke_by_risk)])[contacted]


def net_value(breaks_reached, contacts, uplift, value, cost_share):
    return (breaks_reached * uplift * value - contacts * cost_share) * PER / n


ranked = scores.sort_values("risk", ascending=False)["broke"].values
model_reached = reached(ranked)
random_reached = contacted * base_rate
model_curve = net_value(model_reached, contacted, UPLIFT, VALUE_MONTHS, COST_SHARE)
random_curve = net_value(random_reached, contacted, UPLIFT, VALUE_MONTHS, COST_SHARE)

boot = []
for _ in range(N_BOOT):
    sample = scores.sample(n, replace=True, random_state=rng.integers(1_000_000_000))
    boot.append(net_value(reached(sample.sort_values("risk", ascending=False)["broke"].values),
                          contacted, UPLIFT, VALUE_MONTHS, COST_SHARE))
band_low, band_high = np.percentile(boot, [2.5, 97.5], axis=0)

i = int(round(FLAG_SHARE * 100))
precision = model_reached[i] / contacted[i]
contacts = contacted[i] / n * PER
would_break = model_reached[i] / n * PER
months_gained = would_break * UPLIFT * VALUE_MONTHS
cost = contacts * COST_SHARE
breakeven_targeted = COST_SHARE / (precision * VALUE_MONTHS)
breakeven_random = COST_SHARE / (base_rate * VALUE_MONTHS)
effect = proportion_effectsize(precision, precision * (1 - UPLIFT))
ab_test_n = np.ceil(NormalIndPower().solve_power(effect, alpha=0.05, power=0.8))

summary = pd.DataFrame([
    ["members_at_week4", PER],
    ["contacted", contacts],
    ["contacted_who_would_break", would_break],
    ["precision", precision],
    ["breaks_prevented", would_break * UPLIFT],
    ["member_months_gained", months_gained],
    ["cost_member_months", cost],
    ["net_member_months", months_gained - cost],
    ["roi", (months_gained - cost) / cost],
    ["breakeven_uplift_targeted", breakeven_targeted],
    ["breakeven_uplift_random", breakeven_random],
    ["ab_test_n_per_group", ab_test_n],
    ["ab_test_members_at_week4", np.ceil(2 * ab_test_n / FLAG_SHARE)],
], columns=["metric", "value"])
summary.to_csv(OUT / "roi_summary.csv", index=False)

pd.DataFrame({"share_contacted": shares, "contacts_per_1000": contacted / n * PER,
              "breaks_reached_model_per_1000": model_reached / n * PER,
              "breaks_reached_random_per_1000": random_reached / n * PER,
              "net_model": model_curve, "net_model_low": band_low, "net_model_high": band_high,
              "net_random": random_curve}).to_csv(OUT / "roi_targeting_curve.csv", index=False)

values = np.round(np.arange(1, 12.01, 0.25), 2)
costs = [0.25, 0.5, 1.0]
breakeven = pd.DataFrame([(c, v, c / (precision * v), c / (base_rate * v)) for c in costs for v in values],
                         columns=["cost_share", "value_months", "uplift_targeted", "uplift_random"])
breakeven.to_csv(OUT / "roi_breakeven.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5.2))
x = shares * 100
ax.fill_between(x, band_low, band_high, color=NAVY, alpha=0.12, lw=0)
ax.plot(x, model_curve, color=NAVY, lw=2.6, label="Contact by predicted risk (model after 4 weeks)")
ax.plot(x, random_curve, color=SAND, lw=2.6, ls="--", label="Contact at random")
ax.axhline(0, color=GREY, lw=0.9)
ax.scatter(x[i], model_curve[i], s=60, color=CORAL, zorder=5)
ax.annotate(f"Riskiest {FLAG_SHARE:.0%}: +{model_curve[i]:.0f}", xy=(x[i], model_curve[i]),
            xytext=(x[i] - 6, model_curve[i] + 30), fontsize=9.5, color=CORAL, ha="right",
            arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.8))
ax.xaxis.set_major_formatter(mtick.PercentFormatter(100))
ax.set_xlim(0, 100)
ax.set_ylim(-40, 135)
ax.set_xlabel("Share of members contacted, riskiest first")
ax.set_ylabel(f"Net gain per {PER:,} members\n(membership-months)")
ax.set_title("Net value of outreach under the base-case assumptions")
subtitle(ax, f"Scenario: contact = {COST_SHARE} monthly fee · {UPLIFT:.0%} lower break risk · "
             f"prevented break = {VALUE_MONTHS:.1f} months · band = 95% bootstrap CI")
ax.legend(loc="lower left", fontsize=9)
footer(fig)
save(fig, "10_targeting_curve.png")

fig, ax = plt.subplots(figsize=(9, 5.4))
base = breakeven[breakeven["cost_share"] == COST_SHARE]
ax.fill_between(base["value_months"], base["uplift_targeted"] * 100, 30, color=NAVY, alpha=0.08, lw=0)
for c, lw in zip(costs, [1.4, 2.6, 1.4]):
    g = breakeven[breakeven["cost_share"] == c]
    ax.plot(g["value_months"], g["uplift_targeted"] * 100, color=NAVY, lw=lw, alpha=1 if c == COST_SHARE else 0.6)
    end = g.iloc[-1]
    ax.text(end["value_months"] + 0.15, end["uplift_targeted"] * 100, f"targeted, cost {c:g}", va="center", fontsize=8.5, color=NAVY)
ax.plot(base["value_months"], base["uplift_random"] * 100, color=SAND, lw=2.6, ls="--")
end = base.iloc[-1]
ax.text(end["value_months"] + 0.15, end["uplift_random"] * 100, f"random, cost {COST_SHARE:g}", va="center", fontsize=8.5, color="#8A6D2B")
ax.scatter(VALUE_MONTHS, UPLIFT * 100, s=80, marker="D", color="white", edgecolor="#2B2B2B", lw=1.4, zorder=5)
ax.annotate(f"Base case: {UPLIFT:.0%} effect, {VALUE_MONTHS:.1f} months\nrandom outreach roughly breaks even here",
            xy=(VALUE_MONTHS, UPLIFT * 100), xytext=(8.7, 24.5), fontsize=9, color="#2B2B2B",
            bbox=dict(boxstyle="round,pad=0.4", fc=LIGHT, ec="none"),
            arrowprops=dict(arrowstyle="-", color="#2B2B2B", lw=0.8))
ax.text(5.6, 28.2, f"pays off when targeted (cost {COST_SHARE:g})", fontsize=8.5, color=NAVY)
ax.set_xlim(1, 14.2)
ax.set_ylim(0, 30)
ax.set_xticks([1, 3, 6, 9, 12])
ax.set_xlabel("Value of one prevented break (membership-months)")
ax.set_ylabel("Cut in break risk needed to break even (%)")
ax.set_title("What it takes for outreach to pay for itself")
subtitle(ax, f"Contacting the riskiest {FLAG_SHARE:.0%} · cost per contact in monthly fees · "
             f"targeting lowers the bar by a factor of {precision / base_rate:.2f}")
footer(fig)
save(fig, "11_breakeven_map.png")

print(summary.round(3).to_string(index=False))
print(f"Contacted at {FLAG_SHARE:.0%}: {contacted[i]} of {n}")
print(f"Highest net value on the curve: {model_curve.max():.1f} at {shares[int(np.argmax(model_curve))]:.0%} contacted")
