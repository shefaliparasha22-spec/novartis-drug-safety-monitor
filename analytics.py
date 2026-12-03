"""Analytics: monthly trend, anomaly flags, and disproportionality (PRR) signals."""
import math

import numpy as np
import pandas as pd


def monthly_series(daily_counts, drop_current_month=True):
    """Turn openFDA daily counts [{"time": "YYYYMMDD", "count": n}] into monthly totals."""
    if not daily_counts:
        return pd.DataFrame(columns=["month", "reports"])
    df = pd.DataFrame(daily_counts)
    df["date"] = pd.to_datetime(df["time"], format="%Y%m%d")
    m = df.set_index("date")["count"].resample("MS").sum()
    if drop_current_month:  # the current month is still incomplete
        first_of_month = pd.Timestamp.today().normalize().replace(day=1)
        m = m[m.index < first_of_month]
    return m.rename("reports").rename_axis("month").reset_index()


def flag_anomalies(monthly, window=12, z_threshold=2.0, min_periods=6, min_lift=1.2):
    """Flag months where reports are far above the trailing average.

    Each month is compared with the mean and std of the previous `window`
    months (the month itself is excluded, so a spike can't hide itself).
    It must also be at least `min_lift` x the baseline (default +20%), so tiny
    wiggles in a very flat series are not flagged.
    """
    df = monthly.copy()
    trailing = df["reports"].shift(1).rolling(window, min_periods=min_periods)
    df["baseline"] = trailing.mean()
    df["std"] = trailing.std().replace(0, np.nan)
    df["z_score"] = (df["reports"] - df["baseline"]) / df["std"]
    df["anomaly"] = (df["z_score"].fillna(0) > z_threshold) & (df["reports"] >= min_lift * df["baseline"])
    return df


def _yates_chi2(a, b, c, d):
    n = a + b + c + d
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    if denom == 0:
        return 0.0
    return n * (max(abs(a * d - b * c) - n / 2, 0) ** 2) / denom


def prr_table(drug_reactions, all_reactions, n_drug, n_all, min_cases=3):
    """Proportional Reporting Ratio for each reaction of one drug.

                         reaction   other reactions
        this drug           a             b
        all other drugs     c             d

    PRR = [a/(a+b)] / [c/(c+d)]
    Signal (Evans et al. 2001 criteria): PRR >= 2, a >= 3, chi-square >= 4.
    """
    overall = {r["term"]: r["count"] for r in all_reactions}
    rows = []
    for r in drug_reactions:
        term, a = r["term"], int(r["count"])
        if term not in overall or a < min_cases:
            continue
        b = max(n_drug - a, 0)
        c = max(overall[term] - a, 0)
        d = max(n_all - n_drug - c, 0)
        if a + b == 0 or c == 0 or c + d == 0:
            continue
        prr = (a / (a + b)) / (c / (c + d))
        se = math.sqrt(max(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d), 0))
        rows.append({
            "reaction": term.title(),
            "cases": a,
            "prr": prr,
            "ci_low": math.exp(math.log(prr) - 1.96 * se),
            "ci_high": math.exp(math.log(prr) + 1.96 * se),
            "chi2": _yates_chi2(a, b, c, d),
        })
    df = pd.DataFrame(rows, columns=["reaction", "cases", "prr", "ci_low", "ci_high", "chi2"])
    df["signal"] = (df["prr"] >= 2) & (df["cases"] >= 3) & (df["chi2"] >= 4)
    return df.sort_values(["signal", "prr"], ascending=False).reset_index(drop=True)
