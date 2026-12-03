"""Small client for the public openFDA API (human drugs).

Endpoints used:
  - drug/event.json : FAERS adverse event reports
  - drug/label.json : FDA drug labels (package inserts)

No API key is needed. Without a key openFDA allows ~240 requests/min and
~1,000/day per IP. If you set OPENFDA_API_KEY (free at open.fda.gov) the
daily limit goes up to 120,000.
"""
import os
import time

import requests

EVENT_URL = "https://api.fda.gov/drug/event.json"
LABEL_URL = "https://api.fda.gov/drug/label.json"


class OpenFDAError(Exception):
    pass


def _get(url, params):
    params = {k: v for k, v in params.items() if v not in (None, "")}
    key = os.getenv("OPENFDA_API_KEY")
    if key:
        params["api_key"] = key
    for attempt in range(4):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code == 404:  # openFDA returns 404 when nothing matches
            return {"meta": {"results": {"total": 0}}, "results": []}
        if r.status_code == 429:  # rate limited -> back off and retry
            time.sleep(2 ** attempt)
            continue
        if r.status_code >= 400:
            try:
                msg = r.json().get("error", {}).get("message", r.text)
            except ValueError:
                msg = r.text
            raise OpenFDAError(f"openFDA error {r.status_code}: {msg}")
        return r.json()
    raise OpenFDAError("openFDA rate limit hit. Wait a minute or set OPENFDA_API_KEY.")


def _clean(value):
    return str(value).replace('"', "")


def build_event_search(manufacturer=None, brand=None, start=None, end=None,
                       serious=None, death=None):
    """Build an openFDA `search` string for FAERS reports."""
    parts = []
    if manufacturer:
        parts.append(f'patient.drug.openfda.manufacturer_name:"{_clean(manufacturer)}"')
    if brand:
        parts.append(f'patient.drug.openfda.brand_name.exact:"{_clean(brand)}"')
    if start and end:
        parts.append(f"receivedate:[{start} TO {end}]")
    if serious:
        parts.append("serious:1")
    if death:
        parts.append("seriousnessdeath:1")
    return " AND ".join(parts)


def event_total(search):
    """Number of FAERS reports matching a search."""
    data = _get(EVENT_URL, {"search": search, "limit": 1})
    return int(data.get("meta", {}).get("results", {}).get("total", 0))


def event_count(field, search, limit=100):
    """Aggregate counts, e.g. field='patient.reaction.reactionmeddrapt.exact'.

    Returns a list of {"term": ..., "count": ...} (or {"time": ..., "count": ...}
    for date fields).
    """
    params = {"search": search, "count": field}
    if field != "receivedate":  # limit is not allowed on date counts
        params["limit"] = limit
    return _get(EVENT_URL, params).get("results", [])


def company_brands(manufacturer, limit=1000):
    """Brand names the FDA label database lists for this manufacturer.

    Used to keep only the company's own drugs, because FAERS reports also list
    the other drugs a patient was taking.
    """
    data = _get(LABEL_URL, {
        "search": f'openfda.manufacturer_name:"{_clean(manufacturer)}"',
        "count": "openfda.brand_name.exact",
        "limit": limit,
    })
    return sorted({r["term"].upper() for r in data.get("results", [])})


LABEL_SECTIONS = [
    "boxed_warning", "indications_and_usage", "dosage_and_administration",
    "contraindications", "warnings_and_cautions", "warnings",
    "adverse_reactions", "drug_interactions", "use_in_specific_populations",
    "pregnancy", "overdosage", "mechanism_of_action",
]


def get_label(brand):
    """Latest FDA label for a brand as {section_name: text}.

    FAERS brand names are UPPERCASE but label brand names are often mixed case,
    so try a case-insensitive search first, then fall back to other fields.
    """
    name = _clean(brand)
    searches = [
        f'openfda.brand_name:"{name}"',          # case-insensitive match
        f'openfda.brand_name.exact:"{name}"',    # exact match
        f'openfda.generic_name:"{name}"',        # sometimes listed as generic
    ]
    rec = None
    for search in searches:
        try:
            data = _get(LABEL_URL, {"search": search, "sort": "effective_time:desc", "limit": 1})
        except OpenFDAError:
            data = _get(LABEL_URL, {"search": search, "limit": 1})  # retry without sort
        results = data.get("results", [])
        if results:
            rec = results[0]
            break
    if rec is None:
        return {}
    label = {}
    for sec in LABEL_SECTIONS:
        if sec in rec:
            text = " ".join(rec[sec]) if isinstance(rec[sec], list) else str(rec[sec])
            label[sec] = text
    return label