# bipd-lapse-check

What happens after a small trucking carrier's federal liability filing gets cancelled, and can public FMCSA data flag who is likely to lapse next year?

Every for-hire motor carrier with MC authority must keep a BIPD (bodily injury and property damage) liability filing on file with FMCSA. When an insurer cancels it, the carrier either already has a new policy filed, gets one filed fast, or loses its authority. FMCSA publishes all of this, policy by policy, on data.transportation.gov. This repo turns those files into lapse rates, a "rescue window," and a simple lapse model for fleets of 1 to 25 trucks.

## Who this is for

[Redoubt Insurance](https://redoubt.insure) (YC Fall 2026) is building an autonomous commercial insurance company, starting with trucking. It runs as a brokerage today, and its trucking page focuses on 1 to 25 truck fleets, new MC authority, and renewal shopping ([YC profile](https://www.ycombinator.com/companies/redoubt-insurance), [trucking page](https://redoubt.insure/trucking)). The launch post describes agents that keep a model of each customer's business across policy changes and renewals. A broker of small fleets sees cancellations, switches, and lapses every week, and the public filing record shows how those play out across the whole market.

## What I built

- `src/fetch.py` pulls five public FMCSA datasets through the Socrata API. These are ended insurance filings (InsHist), active filings (Insur), authority revocations, the carrier census (fleet size, state, registration date only, no names or phones), and 2023 to 2024 roadside inspections aggregated per DOT number on the server.
- `src/analyze.py` builds 1.83 million BIPD primary policies for MC dockets and does two things.
  1. **Event study.** Every 2024 BIPD primary cancellation is classed as a switch (another policy already in force on the cancel date) or a lapse (nothing in force). For lapses it measures days until the next filing and whether FMCSA revoked authority within 180 days.
  2. **Lapse model.** For every carrier with 1 to 25 power units and a BIPD policy in force on January 1, 2025, it predicts whether the carrier had a 2025 cancellation that left it uncovered for more than 30 days. Features only use data from before 2025. It compares fleet size and authority age, then adds inspections (out-of-service rates, inspections per truck), then insurance history (prior lapses, prior cancellations, insurer count, current policy age). Logistic regression, 5-fold cross-validated AUC.
- `tests/` checks the event logic on a small synthetic book and checks that every number in the table below equals `results/summary.json`.

## Results

| key | value |
|---|---|
| `events_2024` | 256,957 |
| `share_switch_not_lapse_pct` | 62.1% |
| `lapses_2024` | 97,464 |
| `lapse_back_within_30d_pct` | 12.2% |
| `lapse_never_back_pct` | 76.6% |
| `lapse_revoked_180d_pct` | 77.0% |
| `median_days_cancel_to_revocation` | 7 |
| `median_days_to_new_filing_if_back_within_year` | 19 |
| `back_within_year_share_in_first_14d_pct` | 45.4% |
| `revoked_then_back_pct_of_revoked` | 22.1% |
| `small_fleet_lapse_share_pct` | 84.2% |
| `cohort_carriers_1_25pu` | 326,780 |
| `cohort_lapse_2025_pct` | 16.1% |
| `auc_size_and_age` | 0.695 |
| `auc_plus_inspections` | 0.732 |
| `auc_plus_insurance_history` | 0.726 |
| `auc_all` | 0.76 |
| `top_decile_lift_all` | 2.82 |
| `lapse_2025_pct_no_prior_lapse` | 14.86% |
| `lapse_2025_pct_2plus_prior_lapses` | 49.31% |
| `lapse_2025_pct_new_authority` | 34.9% |
| `lapse_2025_pct_older_authority` | 14.2% |

**After a cancellation.** In 2024, 62.1% of BIPD primary cancellations were switches, with a new policy already filed. The other 97,464 left the carrier with nothing on file. Only 12.2% of those got a new filing within 30 days, and 76.6% never got one through December 2026. FMCSA revoked authority within 180 days for 77.0%, with a median of 7 days after the cancel date. When a lapsed carrier did come back within a year, the median gap was 19 days and 45.4% came back inside two weeks, so the window to rescue a lapsed account is short. Fleets of 1 to 25 trucks made up 84.2% of all lapses, and single-truck carriers came back least often (`results/lapse_by_fleet_size.csv`).

**Renewal dates are safer than mid-term.** Cancellations that land 330 to 400 days into a policy, around renewal, were lapses only 21.9% of the time. Mid-term cancellations (90 to 329 days) were lapses 44.6% of the time (`results/cancellations_by_tenure.csv`).

**Who lapses next year.** Of 326,780 small carriers with a policy in force on January 1, 2025, 16.1% had a 2025 cancellation that left them uncovered for over 30 days. Fleet size and authority age alone rank them at AUC 0.695. Adding inspections or insurance history each gets to about 0.73, and all of it together reaches 0.76. The top decile lapsed at 45.46% and the bottom decile at 1.94% (`results/model_deciles.csv`). The simplest signal is the filing record itself. Carriers with two or more lapses in 2023 to 2024 lapsed again 49.31% of the time, against 14.86% for carriers with none. New authorities (under one year old) lapsed at 34.9% against 14.2%.

## How to run

```
python3 -m venv .venv && .venv/bin/pip install pandas scikit-learn pytest
.venv/bin/python src/fetch.py      # about 15 minutes, writes data/raw/ (gitignored)
.venv/bin/python src/analyze.py    # about 30 seconds, writes results/
.venv/bin/python -m pytest -q tests
```

## Limits

- The census is today's snapshot, so fleet size and state are as of December 2026, not January 2025. Carriers that left the business often stop updating it.
- "Never back" means no new BIPD primary filing on the same MC docket through the data end. A carrier could come back under a new docket, or the filing could be under a different form.
- A lapse here is a filing record event. It does not say whether a truck drove uninsured, and it does not separate insurer-initiated from carrier-requested cancellations.
- The model is a baseline with plain logistic regression and no tuning. It ranks carriers, it does not price them.
- Only aggregates are committed. The code can rebuild carrier-level tables locally from public data, but no carrier is listed in this repo.

## Data

All data is public US government data from FMCSA on [data.transportation.gov](https://data.transportation.gov). Datasets used are InsHist All With History (`6sqe-dvqs`), Insur All With History (`ypjt-5ydn`), Revocation All With History (`sa6p-acbp`), Company Census File (`az4n-8mr2`), and Vehicle Inspection File (`fx4q-ay7w`). Pulled December 22, 2026.

MIT license for the code.
