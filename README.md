# Novartis Drug Safety Monitor

An interactive pharmacovigilance dashboard built on public FDA data. It tracks adverse event
reports for Novartis drugs, flags unusual spikes, detects drug–reaction safety signals with
disproportionality analysis, and answers questions about each drug's FDA label using RAG.

> Unofficial portfolio project. Not affiliated with or endorsed by Novartis.
> Adverse event reports do not prove that a drug caused an event.

## Features
| Tab | What it does |
|---|---|
| Trend & anomalies | Monthly FAERS reports with a trailing 12-month z-score to flag spikes |
| Drugs & reactions | Most-reported Novartis drugs and reactions (other drugs patients took are filtered out) |
| Signal detection | Proportional Reporting Ratio (PRR) with 95% CI and chi-square, using Evans criteria |
| Ask the label | RAG Q&A over the official FDA label (TF-IDF retrieval + optional LLM) |

## Data
- [openFDA](https://open.fda.gov) drug adverse events (FAERS): `drug/event.json`
- openFDA drug labels: `drug/label.json`

No sign-up or API key needed. Optional: get a free key at open.fda.gov and set
`OPENFDA_API_KEY` for higher rate limits.

## Run locally
```bash
cd novartis_safety_app
python -m venv venv
venv\Scripts\activate            # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
pytest -q                        # 4 tests should pass
streamlit run app.py
```

Optional LLM answers in "Ask the label":
```bash
pip install openai               # or: pip install anthropic
set OPENAI_API_KEY=sk-...        # Mac/Linux: export OPENAI_API_KEY=sk-...
```

## Deploy for free (to get a live link for your resume)
1. Push this folder to a public GitHub repo.
2. Go to share.streamlit.io, click **New app**, pick the repo, and set main file `app.py`.
3. Optional: add `OPENFDA_API_KEY` / `OPENAI_API_KEY` under **Settings > Secrets**.

## Project structure
```
app.py              Streamlit UI
openfda_client.py   openFDA API client (retries, rate-limit backoff)
analytics.py        Monthly series, anomaly detection, PRR signal detection
label_qa.py         Label chunking, TF-IDF retrieval, optional LLM answer
tests/              Unit tests for the analytics and retrieval
```

## Methods
- **Anomaly detection:** each month is compared with the mean and standard deviation of the
  previous 12 months. It is flagged when z > 2 (adjustable) and reports are at least 20% above baseline.
- **PRR:** `(a/(a+b)) / (c/(c+d))` from a 2×2 table of this drug vs all other drugs, with or
  without the reaction. A signal requires PRR ≥ 2, at least 3 cases, and Yates chi-square ≥ 4
  (Evans et al., 2001).
- **RAG:** label sections are split into 120-word overlapping chunks and ranked by TF-IDF cosine
  similarity. The LLM answers only from the retrieved chunks and cites them.

## Limitations
FAERS is voluntary reporting, so counts are affected by news, lawsuits and new launches.
Reports can be duplicated. Brand filtering relies on manufacturer names in the FDA label data.
