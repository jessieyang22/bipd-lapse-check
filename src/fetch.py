"""Pull the public FMCSA files this project uses from data.transportation.gov (Socrata).

Everything lands in data/raw/ (gitignored). Only aggregates are committed.
Run: python src/fetch.py
"""
import csv
import io
import os
import sys
import time
import urllib.parse
import urllib.request

BASE = "https://data.transportation.gov/resource"
RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PAGE = 50000
UA = "bipd-lapse-check/0.1 (public data research)"

YEARS = ["2023", "2024", "2025", "2026"]


def years_like(col, years):
    return "(" + " OR ".join(f"{col} like '%/{y}'" for y in years) + ")"


PULLS = {
    # Ended insurance filings (BIPD only), ended 2023 or later
    "inshist_bipd.csv": (
        "6sqe-dvqs",
        "docket_number,dot_number,mod_col_1,mod_col_3,ins_class_code,min_cov_amount,"
        "policy_no,effective_date,cancl_effective_date,cancl_method,name_company",
        "mod_col_3 like 'BIPD%' AND " + years_like("cancl_effective_date", YEARS),
    ),
    # Active insurance filings, BIPD (ins_type_code 1)
    "insur_active_bipd.csv": (
        "ypjt-5ydn",
        "prefix_docket_number,ins_type_code,ins_class_code,max_cov_amount,policy_no,"
        "effective_date,name_company",
        "ins_type_code='1'",
    ),
    # Authority revocations 2023 onward
    "revocations.csv": (
        "sa6p-acbp",
        "docket_number,dot_number,type_license,order1_serve_date,order2_type_desc,order2_effective_date",
        years_like("order2_effective_date", YEARS),
    ),
    # Census: carriers only (no names, phones, or addresses are pulled)
    "census.csv": (
        "az4n-8mr2",
        "dot_number,docket1prefix,docket1,status_code,carrier_operation,power_units,"
        "total_drivers,phy_state,add_date,classdef,hm_ind",
        "carrier_operation='A' AND power_units!='0' AND docket1prefix='MC'",
    ),
}

# Inspections aggregated server side per DOT number for 2023-2024
INSP_AGG = {
    "insp_all.csv": "insp_date between '20230101' and '20241231'",
    "insp_veh_oos.csv": "insp_date between '20230101' and '20241231' AND vehicle_oos_total!='0'",
    "insp_drv_oos.csv": "insp_date between '20230101' and '20241231' AND driver_oos_total!='0'",
    "insp_veh_level.csv": "insp_date between '20230101' and '20241231' AND insp_level_id in ('1','2','5')",
}


def get(url, tries=5):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.read().decode("utf-8")
        except Exception as e:  # noqa: BLE001
            print("retry", i, e, file=sys.stderr)
            time.sleep(10 * (i + 1))
    raise RuntimeError("failed " + url)


def paged(dataset, params, out):
    path = os.path.join(RAW, out)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print("skip", out)
        return
    offset, header, rows = 0, None, 0
    with open(path + ".part", "w", newline="") as f:
        w = csv.writer(f)
        while True:
            q = dict(params, **{"$limit": PAGE, "$offset": offset})
            url = f"{BASE}/{dataset}.csv?" + urllib.parse.urlencode(q)
            text = get(url)
            rdr = list(csv.reader(io.StringIO(text)))
            if not rdr:
                break
            if header is None:
                header = rdr[0]
                w.writerow(header)
            body = rdr[1:]
            w.writerows(body)
            rows += len(body)
            print(out, rows, flush=True)
            if len(body) < PAGE:
                break
            offset += PAGE
    os.rename(path + ".part", path)


def main():
    os.makedirs(RAW, exist_ok=True)
    only = sys.argv[1:]
    for out, (ds, sel, where) in PULLS.items():
        if only and out not in only:
            continue
        paged(ds, {"$select": sel, "$where": where, "$order": ":id"}, out)
    for out, where in INSP_AGG.items():
        if only and out not in only:
            continue
        paged(
            "fx4q-ay7w",
            {"$select": "dot_number, count(*) as n", "$where": where,
             "$group": "dot_number", "$order": "dot_number"},
            out,
        )


if __name__ == "__main__":
    main()
