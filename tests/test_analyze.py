import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from analyze import cancellation_events, next_filing_gap, norm_docket, revoked_within  # noqa: E402

T = pd.Timestamp


def policies():
    rows = [
        # MC1: cancelled 2024-03-01 while a new policy started 2024-02-15 -> switch, not a lapse
        ("MC1", "A", T("2023-03-01"), T("2024-03-01"), "Cancelled"),
        ("MC1", "B", T("2024-02-15"), pd.NaT, "Active"),
        # MC2: cancelled 2024-05-01, new filing 2024-05-11 -> lapse, back in 10 days
        ("MC2", "C", T("2023-05-01"), T("2024-05-01"), "Cancelled"),
        ("MC2", "D", T("2024-05-11"), pd.NaT, "Active"),
        # MC3: cancelled 2024-06-01, never back
        ("MC3", "E", T("2024-01-01"), T("2024-06-01"), "Cancelled"),
        # MC4: replaced (not a cancellation event)
        ("MC4", "F", T("2023-01-01"), T("2024-01-01"), "Replaced"),
    ]
    p = pd.DataFrame(rows, columns=["dk", "policy_no", "eff", "end", "mod_col_1"])
    p["cancl_method"] = "CANCEL"
    return p


def test_norm_docket_strips_padding():
    s = pd.Series(["MC022944", "MC1513399", "", None])
    out = norm_docket(s).tolist()
    assert out[0] == "MC22944" and out[1] == "MC1513399"
    assert pd.isna(out[2]) and pd.isna(out[3])


def test_cancellation_events_switch_vs_lapse():
    p = policies()
    ev = cancellation_events(p, 2024).set_index("dk")
    assert set(ev.index) == {"MC1", "MC2", "MC3"}
    assert bool(ev.loc["MC1", "covered_on_date"]) is True
    assert bool(ev.loc["MC2", "covered_on_date"]) is False
    assert bool(ev.loc["MC3", "covered_on_date"]) is False


def test_next_filing_gap():
    p = policies()
    ev = cancellation_events(p, 2024)
    ev["gap"] = next_filing_gap(p, ev)
    g = ev.set_index("dk").gap
    assert g["MC2"] == 10
    assert np.isnan(g["MC3"])


def test_revoked_within_window():
    p = policies()
    ev = cancellation_events(p, 2024)
    rev = pd.DataFrame({"dk": ["MC3", "MC2"], "rev": [T("2024-06-08"), T("2025-06-01")]})
    d = pd.Series(revoked_within(rev, ev, 180), index=ev.dk)
    assert d["MC3"] == 7
    assert np.isnan(d["MC2"])  # 13 months later, outside the window


def test_readme_numbers_match_results():
    """Every number in the README headline table must equal results/summary.json."""
    s = json.load(open(os.path.join(ROOT, "results", "summary.json")))
    readme = open(os.path.join(ROOT, "README.md")).read()
    rows = re.findall(r"^\| `([a-z0-9_\-]+)` \| ([^|]+) \|", readme, flags=re.M)
    assert len(rows) >= 10, "headline table missing"
    for key, val in rows:
        want = s[key]
        got = float(val.strip().replace(",", "").rstrip("%"))
        assert abs(got - float(want)) < 1e-9, f"{key}: README {got} vs results {want}"


def test_model_table_matches_csv():
    m = pd.read_csv(os.path.join(ROOT, "results", "model_auc.csv")).set_index("features")
    s = json.load(open(os.path.join(ROOT, "results", "summary.json")))
    for f in m.index:
        assert m.loc[f, "auc"] == s[f"auc_{f}"]
    # adding public data should beat size and age alone
    assert s["auc_all"] > s["auc_size_and_age"]
