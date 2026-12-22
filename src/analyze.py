"""BIPD lapse check: what happens after a trucking carrier's liability filing is cancelled,
and can public data flag who is likely to lapse next year.

Inputs (data/raw/, from src/fetch.py, all public FMCSA files on data.transportation.gov):
  inshist_bipd.csv, insur_active_bipd.csv, revocations.csv, census.csv, insp_*.csv
Outputs (results/): summary.json plus aggregate CSVs. No carrier-level file is written.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "results")

EVENT_YEAR = 2024          # cancellations studied (gives 12+ months of follow-up)
AS_OF = pd.Timestamp("2025-01-01")   # model cutoff, features use data before this
OUTCOME_END = pd.Timestamp("2025-12-31")
RECOVER_DAYS = 30
REVOKE_DAYS = 180


def norm_docket(s):
    s = s.fillna("").astype(str).str.strip()
    num = pd.to_numeric(s.str[2:], errors="coerce")
    out = s.str[:2] + num.astype("Int64").astype(str)
    return out.where(num.notna(), None)


def mdy(s):
    return pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")


def load_policies():
    h = pd.read_csv(os.path.join(RAW, "inshist_bipd.csv"), dtype=str)
    h = h[h.ins_class_code == "P"].copy()
    h["dk"] = norm_docket(h.docket_number)
    h["eff"] = mdy(h.effective_date)
    h["end"] = mdy(h.cancl_effective_date)
    a = pd.read_csv(os.path.join(RAW, "insur_active_bipd.csv"), dtype=str)
    a = a[a.ins_class_code == "P"].copy()
    a["dk"] = norm_docket(a.prefix_docket_number)
    a["eff"] = mdy(a.effective_date)
    a["end"] = pd.NaT
    a["mod_col_1"] = "Active"
    a["cancl_method"] = None
    cols = ["dk", "policy_no", "eff", "end", "mod_col_1", "cancl_method", "name_company"]
    p = pd.concat([h[cols], a[cols]], ignore_index=True)
    p = p[p.dk.notna() & p.dk.str.startswith("MC") & p.eff.notna()]
    return p.reset_index(drop=True)


def load_revocations():
    r = pd.read_csv(os.path.join(RAW, "revocations.csv"), dtype=str)
    r = r[r.order2_type_desc == "INVOLUNTARY REVOCATION"].copy()
    r["dk"] = norm_docket(r.docket_number)
    r["rev"] = mdy(r.order2_effective_date)
    return r[r.dk.notna() & r.rev.notna()][["dk", "rev"]].drop_duplicates()


def load_census():
    c = pd.read_csv(os.path.join(RAW, "census.csv"), dtype=str)
    c["dot"] = pd.to_numeric(c.dot_number, errors="coerce")
    c["dk"] = "MC" + pd.to_numeric(c.docket1, errors="coerce").astype("Int64").astype(str)
    c["pu"] = pd.to_numeric(c.power_units, errors="coerce")
    c["drivers"] = pd.to_numeric(c.total_drivers, errors="coerce")
    c["added"] = pd.to_datetime(c.add_date, format="%Y%m%d", errors="coerce")
    c["for_hire"] = c.classdef.fillna("").str.contains("AUTHORIZED FOR HIRE")
    c = c[c.dk.str.match(r"^MC\d+$", na=False) & c.pu.notna()]
    # one row per docket, keep the largest fleet if a docket maps to several DOTs
    c = c.sort_values("pu", ascending=False).drop_duplicates("dk")
    return c[["dk", "dot", "pu", "drivers", "added", "phy_state", "for_hire", "hm_ind"]]


def load_inspections():
    out = None
    for name in ["insp_all", "insp_veh_level", "insp_veh_oos", "insp_drv_oos"]:
        d = pd.read_csv(os.path.join(RAW, name + ".csv"))
        d = d.rename(columns={"n": name})
        out = d if out is None else out.merge(d, on="dot_number", how="outer")
    out = out.fillna(0).rename(columns={"dot_number": "dot"})
    return out


def fleet_band(pu):
    return pd.cut(pu, [0, 1, 5, 25, np.inf], labels=["1", "2-5", "6-25", "26+"])


def next_filing_gap(p, events):
    """Days from each event date to the first policy that starts after it."""
    m = events[["row", "dk", "date"]].merge(p[["dk", "eff"]], on="dk")
    m = m[m.eff > m.date]
    g = (m.eff - m.date).dt.days
    return g.groupby(m.row).min().reindex(events.row).values


def revoked_within(rev, events, days):
    m = events[["row", "dk", "date"]].merge(rev, on="dk")
    d = (m.rev - m.date).dt.days
    m = m[(d >= -30) & (d <= days)]
    first = (m.rev - m.date).dt.days.groupby(m.row).min()
    return first.reindex(events.row).values


def cancellation_events(p, year):
    c = p[(p.mod_col_1 == "Cancelled") & (p.end.dt.year == year)].copy()
    c["tenure"] = (c.end - c.eff).dt.days
    c = c.sort_values("end").drop_duplicates(["dk", "end"])
    ev = c[["dk", "end", "eff", "tenure", "cancl_method", "policy_no"]].rename(columns={"end": "date"})
    ev = ev.reset_index().rename(columns={"index": "pidx"})
    ev["row"] = np.arange(len(ev))
    # another policy in force on the cancel date (a switch, not a lapse)
    m = ev[["row", "dk", "date", "pidx"]].merge(
        p[["dk", "eff", "end"]].reset_index().rename(columns={"index": "pid"}), on="dk")
    m = m[(m.pid != m.pidx) & (m.eff <= m.date) & (m.end.isna() | (m.end > m.date))]
    ev["covered_on_date"] = ev.row.isin(m.row)
    return ev


def tenure_bucket(t):
    return pd.cut(t, [-np.inf, 89, 329, 400, np.inf],
                  labels=["under 90 days", "90-329 days", "330-400 days (renewal)", "over 400 days"])


def pct(x):
    return round(100 * float(x), 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    p = load_policies()
    rev = load_revocations()
    cen = load_census()
    insp = load_inspections()
    data_end = p.end.max()
    summary = {"data_end": str(data_end.date()), "policies_bipd_primary": int(len(p))}

    # ---------- Part 1: what follows a 2024 BIPD cancellation ----------
    ev = cancellation_events(p, EVENT_YEAR)
    ev["gap"] = next_filing_gap(p, ev)
    ev["rev_days"] = revoked_within(rev, ev, REVOKE_DAYS)
    ev = ev.merge(cen[["dk", "pu", "added", "phy_state"]], on="dk", how="left")
    ev["fleet"] = fleet_band(ev.pu).astype(str).replace("nan", "not in census")
    ev["tenure_b"] = tenure_bucket(ev.tenure).astype(str)
    ev["auth_age"] = pd.cut((ev.date - ev.added).dt.days / 365.25, [-np.inf, 1, 3, np.inf],
                            labels=["under 1 yr", "1-3 yrs", "over 3 yrs"]).astype(str)
    lapse = ev[~ev.covered_on_date].copy()
    lapse["back_30"] = lapse.gap <= RECOVER_DAYS
    lapse["back_later"] = (lapse.gap > RECOVER_DAYS)
    lapse["never_back"] = lapse.gap.isna()
    lapse["revoked"] = pd.notna(lapse.rev_days)

    summary["events_2024"] = int(len(ev))
    summary["share_switch_not_lapse_pct"] = pct(ev.covered_on_date.mean())
    summary["lapses_2024"] = int(len(lapse))
    summary["lapse_back_within_30d_pct"] = pct(lapse.back_30.mean())
    summary["lapse_back_after_30d_pct"] = pct(lapse.back_later.mean())
    summary["lapse_never_back_pct"] = pct(lapse.never_back.mean())
    summary["lapse_revoked_180d_pct"] = pct(lapse.revoked.mean())
    rv = lapse.loc[lapse.revoked, "rev_days"]
    summary["median_days_cancel_to_revocation"] = float(np.median(rv))
    back = lapse.loc[lapse.gap.notna() & (lapse.gap <= 365), "gap"]
    summary["median_days_to_new_filing_if_back_within_year"] = float(np.median(back))
    summary["revoked_then_back_pct_of_revoked"] = pct((lapse.revoked & lapse.gap.notna()).sum() / lapse.revoked.sum())

    def agg(df, key):
        g = df.groupby(key)
        t = pd.DataFrame({
            "lapses": g.size(),
            "back_within_30d_pct": (g.back_30.mean() * 100).round(1),
            "never_back_pct": (g.never_back.mean() * 100).round(1),
            "revoked_180d_pct": (g.revoked.mean() * 100).round(1),
        })
        return t.reset_index()

    by_fleet = agg(lapse, "fleet")
    by_ten = agg(lapse, "tenure_b")
    by_age = agg(lapse, "auth_age")
    by_fleet.to_csv(os.path.join(OUT, "lapse_by_fleet_size.csv"), index=False)
    by_ten.to_csv(os.path.join(OUT, "lapse_by_policy_tenure.csv"), index=False)
    by_age.to_csv(os.path.join(OUT, "lapse_by_authority_age.csv"), index=False)
    st = agg(lapse, "phy_state")
    st = st[st.lapses >= 200].sort_values("lapses", ascending=False)
    st.to_csv(os.path.join(OUT, "lapse_by_state.csv"), index=False)
    # share of all 2024 cancellations that are lapses, by tenure
    tl = ev.groupby("tenure_b").covered_on_date.agg(["size", "mean"]).reset_index()
    tl["lapse_pct"] = ((1 - tl["mean"]) * 100).round(1)
    tl = tl.rename(columns={"size": "cancellations"})[["tenure_b", "cancellations", "lapse_pct"]]
    tl.to_csv(os.path.join(OUT, "cancellations_by_tenure.csv"), index=False)
    # rescue window: days from cancel to new filing, for lapses that come back within a year
    bins = [0, 7, 14, 30, 60, 90, 180, 365]
    rw = pd.cut(back, bins, include_lowest=True).value_counts(sort=False)
    rwd = pd.DataFrame({"days_after_cancel": [str(i) for i in rw.index], "lapses": rw.values})
    rwd["cum_pct"] = (rwd.lapses.cumsum() / len(back) * 100).round(1)
    rwd.to_csv(os.path.join(OUT, "rescue_window.csv"), index=False)
    summary["back_within_year_share_in_first_14d_pct"] = pct((back <= 14).mean())
    ut = lapse[lapse.phy_state == "UT"]
    summary["utah_lapses_2024"] = int(len(ut))
    summary["utah_lapse_back_within_30d_pct"] = pct(ut.back_30.mean())
    small = lapse[lapse.fleet.isin(["1", "2-5", "6-25"])]
    summary["small_fleet_lapse_share_pct"] = pct(len(small) / len(lapse))
    for f in ["1", "6-25"]:
        summary[f"fleet_{f}_never_back_pct"] = float(by_fleet.set_index("fleet").loc[f, "never_back_pct"])

    # ---------- Part 2: can public data flag who lapses in 2025 ----------
    # cohort: MC dockets with a BIPD primary policy in force on AS_OF, 1-25 power units
    inforce = p[(p.eff <= AS_OF) & (p.end.isna() | (p.end > AS_OF))]
    cur = inforce.sort_values("eff").drop_duplicates("dk", keep="last")
    co = cur[["dk", "eff", "name_company"]].merge(cen, on="dk", how="inner")
    co = co[(co.pu >= 1) & (co.pu <= 25) & co.added.notna() & (co.added < AS_OF)].copy()

    # outcome: a 2025 cancellation that left the carrier uncovered and not back within 30 days
    ev25 = cancellation_events(p, 2025)
    ev25 = ev25[~ev25.covered_on_date].copy()
    ev25["gap"] = next_filing_gap(p, ev25)
    bad = ev25[~(ev25.gap <= RECOVER_DAYS)]
    co["y"] = co.dk.isin(bad.dk).astype(int)

    # insurance history features from 2023-2024 only
    hist = p[(p.end >= "2023-01-01") & (p.end < AS_OF)]
    ev23 = pd.concat([cancellation_events(p, 2023), cancellation_events(p, 2024)])
    prior_lapse = ev23[~ev23.covered_on_date].groupby("dk").size()
    prior_cancel = ev23.groupby("dk").size()
    prior_policies = hist.groupby("dk").size()
    insurers = p[(p.eff < AS_OF) & (p.end.isna() | (p.end >= "2023-01-01"))].groupby("dk").name_company.nunique()
    co["prior_lapses"] = co.dk.map(prior_lapse).fillna(0)
    co["prior_cancels"] = co.dk.map(prior_cancel).fillna(0)
    co["prior_policies_ended"] = co.dk.map(prior_policies).fillna(0)
    co["insurers_2y"] = co.dk.map(insurers).fillna(1)
    co["cur_tenure_days"] = (AS_OF - co.eff).dt.days.clip(lower=0)
    co["new_policy_lt90"] = (co.cur_tenure_days < 90).astype(int)

    co = co.merge(insp, on="dot", how="left").fillna({"insp_all": 0, "insp_veh_level": 0,
                                                         "insp_veh_oos": 0, "insp_drv_oos": 0})
    co["log_pu"] = np.log(co.pu)
    co["log_drivers"] = np.log1p(co.drivers.fillna(co.pu))
    co["auth_yrs"] = ((AS_OF - co.added).dt.days / 365.25).clip(upper=40)
    co["new_auth"] = (co.auth_yrs < 1).astype(int)
    co["insp_per_pu"] = co.insp_all / co.pu
    co["no_insp"] = (co.insp_all == 0).astype(int)
    co["veh_oos_rate"] = np.where(co.insp_veh_level > 0, co.insp_veh_oos / co.insp_veh_level.clip(lower=1), 0)
    co["drv_oos_rate"] = np.where(co.insp_all > 0, co.insp_drv_oos / co.insp_all.clip(lower=1), 0)
    co["hazmat"] = (co.hm_ind == "Y").astype(int)

    sets = {
        "size_and_age": ["log_pu", "log_drivers", "auth_yrs", "new_auth"],
        "plus_inspections": ["log_pu", "log_drivers", "auth_yrs", "new_auth",
                             "insp_per_pu", "no_insp", "veh_oos_rate", "drv_oos_rate", "hazmat"],
        "plus_insurance_history": ["log_pu", "log_drivers", "auth_yrs", "new_auth",
                                   "prior_lapses", "prior_cancels", "prior_policies_ended",
                                   "insurers_2y", "cur_tenure_days", "new_policy_lt90"],
    }
    sets["all"] = sorted(set(sets["plus_inspections"]) | set(sets["plus_insurance_history"]))
    y = co.y.values
    skf = StratifiedKFold(5, shuffle=True, random_state=7)
    model_rows = []
    oof_all = None
    for name, cols in sets.items():
        X = co[cols].astype(float).values
        oof = np.zeros(len(co))
        for tr, te in skf.split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        auc = roc_auc_score(y, oof)
        top = oof >= np.quantile(oof, 0.9)
        model_rows.append({"features": name, "auc": round(auc, 3),
                           "top_decile_rate_pct": pct(y[top].mean()),
                           "top_decile_lift": round(y[top].mean() / y.mean(), 2)})
        if name == "all":
            oof_all = oof
    mt = pd.DataFrame(model_rows)
    mt.to_csv(os.path.join(OUT, "model_auc.csv"), index=False)

    # single-feature view: lapse rate by prior-lapse count and by new authority
    pl = co.assign(prior=np.minimum(co.prior_lapses, 2).astype(int)).groupby("prior").y.agg(["size", "mean"]).reset_index()
    pl["lapse_2025_pct"] = (pl["mean"] * 100).round(2)
    pl = pl.rename(columns={"size": "carriers", "prior": "prior_lapses_2023_24 (2 = 2+)"}).drop(columns="mean")
    pl.to_csv(os.path.join(OUT, "lapse_2025_by_prior_lapses.csv"), index=False)
    dec = pd.qcut(pd.Series(oof_all).rank(method="first"), 10, labels=False) + 1
    dd = pd.DataFrame({"decile": dec, "y": y}).groupby("decile").y.agg(["size", "mean"]).reset_index()
    dd["lapse_2025_pct"] = (dd["mean"] * 100).round(2)
    dd = dd.rename(columns={"size": "carriers"}).drop(columns="mean")
    dd.to_csv(os.path.join(OUT, "model_deciles.csv"), index=False)

    summary["cohort_carriers_1_25pu"] = int(len(co))
    summary["cohort_lapse_2025_pct"] = pct(y.mean())
    for r in model_rows:
        summary[f"auc_{r['features']}"] = r["auc"]
        summary[f"top_decile_lift_{r['features']}"] = r["top_decile_lift"]
    pli = pl.set_index("prior_lapses_2023_24 (2 = 2+)")["lapse_2025_pct"]
    summary["lapse_2025_pct_no_prior_lapse"] = float(pli.loc[0])
    summary["lapse_2025_pct_2plus_prior_lapses"] = float(pli.loc[2])
    na = co.groupby("new_auth").y.mean()
    summary["lapse_2025_pct_new_authority"] = pct(na.loc[1])
    summary["lapse_2025_pct_older_authority"] = pct(na.loc[0])

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(mt.to_string(index=False))
    for t in [by_fleet, by_ten, by_age, tl, rwd, pl, dd]:
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
