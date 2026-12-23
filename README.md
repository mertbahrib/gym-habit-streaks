# Re-testing MACFit's "9 visits in 6 weeks" rule on Endomondo workout logs

Demirci et al. (2025) used check-in data from MACFit, Turkey's largest gym chain, to argue that new members who
make about 9 visits in their first six weeks are much more likely to keep training. I worked at MACFit as a
personal trainer for a year, so I wanted to see whether the rule holds outside a gym. MACFit's member data isn't
public, so I re-ran the paper's streak and threshold analyses on Endomondo workout logs from the FitRec dataset (1,364 users,
2008-2015). I then added a landmark analysis, a small early-warning model and a rough cost/benefit scenario.

![Streak survival](figures/01_streak_survival.png)

## What I found

- Half of the users had broken their first streak by week 8. At week 6, 55% were still on streak (MACFit: about
  50%); at week 17, 37% (MACFit: about 20%).
- The first weeks are the risky ones. 23% of users had no workout in their 2nd and 3rd weeks. After that the weekly
  chance of a streak ending falls steadily: 6.6% in weeks 2-6, 4.2% in weeks 7-12, 2.5% in weeks 13-26 and 1.8%
  in weeks 27-52.
- A broken streak is usually a pause, not the end: 96% of users whose streak broke logged more workouts later. So
  "breaking the streak" here means losing the routine, not quitting for good.
- The paper's threshold method gives 10 active days here (bootstrap 95% range 9-12). The separation is almost
  identical at 9, 10 and 11 days, so I read this as "about 9-11", which matches the paper.
- Among users still on streak after week 6, those with 9 or more active days in weeks 0-5 were less likely to
  break their streak later (Cox HR 0.62, 95% CI 0.48-0.81). The link weakens with time but doesn't disappear: each
  extra active day goes with an HR of 0.92 in weeks 7-12, 0.96 in weeks 13-26 and 0.98 after that.
- I couldn't find a sharper cutoff than the paper's own "about two visits a week". The chance of still being on
  streak at week 17 rises steadily with early activity (odds ratio 1.09 per active day), and a spline fits no
  better than a straight line on the logit scale. Once the number of active days is in the Cox model, being above or
  below 9 adds nothing (p = 0.53).
- After four weeks, a five-variable logistic model ranks who will break their streak by week 17 with an
  out-of-fold AUC of 0.75. Counting active days alone already gives 0.73. The two clear signals are few active days
  (odds ratio 0.54 per standard deviation) and a longer time since the last workout (1.69 per standard deviation).

## What I would suggest to a gym

These are Endomondo users, not gym members, so I would treat the points below as things to test on check-in data.

1. **Contact new members after their first empty week.** 23% of users broke their streak right after week 1, before
   any four-week score could flag them. One missed week is still a pause; the second one ends the streak.
2. **Start with a simple list, not a model.** After four weeks, sort the members who are still active by number of
   visits and start with the lowest 30%. In this data 73% of that group broke their streak, against 75% for the
   model's pick and 47% on average. The model can wait until the simple list has proved useful.
3. **Use 9 visits as a first goal, not a finish line.** At week 17, 47% of users with 9-11 early active days
   were still on streak, against 59% with 12-14 and 74% with 18-23. "Twice a week" (12 visits in six weeks) is easy
   to remember and a reasonable next goal to test.
4. **Run an A/B test before rolling anything out.** Take the riskiest 30% after four weeks, contact a random half and
   compare the two halves at week 17. Detecting a 10% cut in break risk needs about 570 members per group, or roughly
   3,800 members who are still on their streak at week 4 (80% power, 5% significance). In the scenario below,
   outreach pays for itself from a cut of about 6%.
5. **Track cancellations next to visits.** Most broken streaks here were pauses, so the next question for a gym is
   which pauses turn into cancelled memberships. This data can't answer that; membership records can.

## Notes on the threshold method

The paper picks the threshold by comparing the early visit counts of members whose streak ended within six weeks
with those whose streak continued. The streak definition already requires activity in most of those weeks, so the
two groups differ partly by construction. On this data the separation reaches an AUC of 0.94, which says more about
the definition than about prediction. A landmark analysis avoids the overlap: it only looks at users who were still
on streak after week 6 and asks what happens next. Early activity still matters in this test, but the difference is
smaller and fades over time.

Only 65 of the 738 users in the landmark analysis had fewer than 9 active days, and only 9 of them broke their streak
in weeks 13-26. That is too few to compare the two groups period by period, so I use the number of active days for
that.

The same overlap affects the early-warning model. Someone who had an empty week just before the checkpoint is
already halfway to a broken streak. Among users who were active in their last observed week, the week-4 AUC drops
from 0.75 to 0.70. About half of the riskiest 30% (48%) had no workout in week 4; among the rest of that group, 66%
broke their streak, against 75% for the whole group.

## Data

Endomondo workouts from the FitRec dataset: 962,190 workout records from 1,364 users. After cleaning, the analysis
uses 813,590 workouts. Ni, Muhlstein & McAuley, *Modeling heart rate and activity data for personalized fitness
recommendation*, WWW 2019.

The raw data is for academic, non-commercial use and is not included here. `00_download_data.py` downloads it from
the UCSD McAuley Lab (1.1 GB). The `tableau/` folder only holds aggregated tables.

Benchmarks:

- Demirci, Tüzün, Ün, Sönmez & Varol, *From Occasional to Steady: Habit Formation Insights From a Comprehensive
  Fitness Study*, arXiv:2501.01779 (2025).
- Health & Fitness Association, Global Retention Report 2026, as reported by Athletech News (December 2026):
  members who came at least twice a week stayed 21.9 months, against a median of 11.4 months for those who averaged
  fewer than 0.8 visits a week in their first 12 weeks. I use the difference only as an upper-end value in the
  cost/benefit scenario.

## Method

Weeks are counted from the week of the first workout, which is week 0. A visit is a day with at least one workout.
A streak needs an active day every week, with one empty week allowed; two empty weeks in a row end it (the same
definition as the paper). A streak that "breaks at week t" has its first empty week at t. Users are censored on
1 January 2016, at the last week where a break could still be seen.

1. Cleaning. I dropped workouts dated outside 2008-2015 (device clock errors such as 1980 or 4016), bike commutes,
   workouts under 5 minutes or over 12 hours, 17,427 duplicates (same user, same start time), and a first workout
   followed by a gap of more than a year.
2. Survival. Kaplan-Meier curve with log-log confidence intervals, weekly hazard, and a log-rank test by main
   activity over the first year (p = 0.14).
3. The six-week rule. The paper's CDF-gap threshold with a bootstrap interval; a week-6 landmark Kaplan-Meier,
   log-rank test and Cox model adjusted for gender and activity, also fitted per active day in weeks 7-12, 13-26
   and 27+;
   a logistic dose-response fit with a spline check.
4. Early warning. Logistic regression after 2, 4 and 6 weeks, using only what was visible by then; users whose
   break was already visible are left out. Out-of-fold AUC from 5-fold cross-validation with a bootstrap interval,
   Brier score and a decile calibration check. The odds ratios in figure 9 come from an unpenalised fit on the
   same data and are per standard deviation, so that signals in different units can be compared.
5. Cost/benefit scenario. Everything is in monthly membership fees, so no currency is assumed. The effect of
   contacting someone, its cost and the value of a prevented break are assumptions, not results.

### How much depends on the streak definition

| Empty weeks that end a streak | Median streak | On streak at week 6 | At week 17 | Landmark HR (≥9 vs <9 days) |
|---|---|---|---|---|
| 2 (paper, used here) | 8 weeks | 55% | 37% | 0.62 (0.48-0.81) |
| 3 | 14 weeks | 64% | 47% | 0.54 (0.44-0.66) |
| 4 | 20 weeks | 69% | 53% | 0.50 (0.42-0.59) |

The direction holds for every definition; the levels don't.

### Cost/benefit scenario

If the 30% of users with the highest predicted risk after four weeks are contacted, 75% of them go on to break
their streak, against 47% on average. Simply picking the 30% with the fewest active days gives 73%. With a contact
costing half a monthly fee, a 10% cut in break risk and a
prevented break worth 10.5 months, this comes to about +86 membership-months per 1,000 members (ROI 57%). With
these inputs random outreach is almost exactly at break-even, and targeted outreach breaks even at a 6.4% effect. Figure 11
shows how the break-even point moves with the cost and with the value of a prevented break. Only an A/B test can
measure the real effect.

## Run it

```
pip install -r requirements.txt
python 00_download_data.py
python 01_prepare.py
python 02_build_panel.py
python 03_survival.py
python 04_six_week_rule.py
python 05_early_warning.py
python 06_roi_simulation.py
python 07_tableau_export.py
```

I ran the scripts from Spyder with the project folder as the working directory (Python 3.14). Figures go to
`figures/`, result tables to `outputs/` and dashboard data to `tableau/`.

| File | What it does |
|---|---|
| `00_download_data.py` | Downloads the FitRec metadata file (1.1 GB) into `data/` |
| `01_prepare.py` | Parses the raw file into one row per workout |
| `02_build_panel.py` | Cleaning, weekly activity per user, streak and break definitions |
| `03_survival.py` | Kaplan-Meier curve, weekly hazard, comparison by activity (figures 1-3) |
| `04_six_week_rule.py` | MACFit threshold, week-6 landmark and Cox models, dose-response, definition check (figures 4-6) |
| `05_early_warning.py` | Logistic models after 2, 4 and 6 weeks, calibration, odds ratios (figures 7-9) |
| `06_roi_simulation.py` | Cost/benefit scenario and break-even analysis (figures 10-11) |
| `07_tableau_export.py` | Aggregated tables for the Tableau dashboard |
| `common.py`, `style.py` | Paths and shared settings; chart style |

The Tableau workbook is `tableau/Gym_Habit_Dashboard.twbx`. It opens in the free Tableau Desktop and has four
sliders for the cost/benefit scenario (monthly fee, contact cost, effect size, value of a prevented break).

![Dashboard](tableau/dashboard_preview.png)

## Limitations

- Endomondo users are people who log their own workouts, not gym members. Their long-run streaks are longer than
  MACFit's (37% vs about 20% at week 17).
- The sample leans towards long-term users: 58% of them were still logging workouts in December 2015, the last
  month of the data. That makes the survival levels hard to compare with gym joiners.
- Most broken streaks are pauses. 96% of users whose streak broke came back, so a broken streak is not a
  cancelled membership.
- The results depend on the streak definition (see the table above).
- Days are UTC calendar days; users' time zones are unknown.
- This is observational data. The hazard and odds ratios describe associations, not effects of an intervention.

## Figures

| | |
|---|---|
| ![](figures/02_weekly_hazard.png) | ![](figures/04_threshold_replication.png) |
| ![](figures/06_landmark_km.png) | ![](figures/05_dose_response.png) |
| ![](figures/08_risk_deciles.png) | ![](figures/09_warning_signs.png) |
| ![](figures/07_early_warning_auc.png) | ![](figures/11_breakeven_map.png) |

Mert Bahri Bekar
