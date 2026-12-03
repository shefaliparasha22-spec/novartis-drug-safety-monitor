import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analytics import flag_anomalies, monthly_series, prr_table  # noqa: E402
from label_qa import chunk_label, retrieve  # noqa: E402


def test_monthly_series_aggregates_days():
    daily = [{"time": "20240105", "count": 3}, {"time": "20240120", "count": 2},
             {"time": "20240203", "count": 7}]
    m = monthly_series(daily, drop_current_month=False)
    assert m["reports"].tolist() == [5, 7]


def test_spike_is_flagged():
    months = pd.date_range("2023-01-01", periods=14, freq="MS")
    reports = [100, 102, 98, 101, 99, 100, 103, 97, 100, 101, 99, 100, 102, 300]
    df = flag_anomalies(pd.DataFrame({"month": months, "reports": reports}))
    assert df["anomaly"].tolist()[-1] is True or bool(df["anomaly"].iloc[-1])
    assert df["anomaly"].iloc[:-1].sum() == 0


def test_prr_math():
    # drug: 1,000 reports, 50 with nausea. Others: 99,000 reports, 990 with nausea.
    drug = [{"term": "NAUSEA", "count": 50}, {"term": "HEADACHE", "count": 10}]
    overall = [{"term": "NAUSEA", "count": 1040}, {"term": "HEADACHE", "count": 9910}]
    t = prr_table(drug, overall, n_drug=1000, n_all=100000)
    nausea = t[t["reaction"] == "Nausea"].iloc[0]
    assert abs(nausea["prr"] - (50 / 1000) / (990 / 99000)) < 1e-9  # = 5.0
    assert bool(nausea["signal"])
    headache = t[t["reaction"] == "Headache"].iloc[0]
    assert not bool(headache["signal"])  # 1% vs 10% -> PRR 0.1


def test_label_retrieval_finds_right_section():
    label = {"adverse_reactions": "The most common adverse reactions were hypotension, "
                                  "hyperkalemia and renal impairment.",
             "dosage_and_administration": "Take one tablet twice daily with or without food."}
    hits = retrieve(chunk_label(label), "What are common adverse reactions?")
    assert hits[0]["section"] == "Adverse Reactions"
