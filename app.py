"""Novartis Drug Safety Monitor — Streamlit app on public FDA data.

Run:  streamlit run app.py
"""
import datetime as dt

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

import label_qa
import openfda_client as fda
from analytics import flag_anomalies, monthly_series, prr_table

ACCENT = "#0460A9"   # chart blue
ALERT = "#D62728"    # anomalies / signals
REACTION_FIELD = "patient.reaction.reactionmeddrapt.exact"
BRAND_FIELD = "patient.drug.openfda.brand_name.exact"

st.set_page_config(page_title="Novartis Drug Safety Monitor", page_icon="💊", layout="wide")


# ---------- cached data access (results cached for 24h) ----------
@st.cache_data(ttl=86400, show_spinner=False)
def c_total(search):
    return fda.event_total(search)


@st.cache_data(ttl=86400, show_spinner=False)
def c_count(field, search, limit=100):
    return fda.event_count(field, search, limit)


@st.cache_data(ttl=86400, show_spinner=False)
def c_brands(manufacturer):
    return fda.company_brands(manufacturer)


@st.cache_data(ttl=86400, show_spinner=False)
def c_label(brand):
    return fda.get_label(brand)


# ---------- sidebar ----------
st.sidebar.header("Filters")
manufacturer = st.sidebar.text_input("Manufacturer (as in FDA data)", "Novartis")
this_year = dt.date.today().year
start_year, end_year = st.sidebar.slider("Report received (years)", 2004, this_year,
                                         (this_year - 5, this_year))
START, END = f"{start_year}0101", f"{end_year}1231"
st.sidebar.caption("Data: openFDA (FAERS + drug labels). Cached for 24 hours.")

company_q = fda.build_event_search(manufacturer=manufacturer, start=START, end=END)
universe_q = fda.build_event_search(start=START, end=END)

st.title("💊 Novartis Drug Safety Monitor")
st.caption("Unofficial portfolio project built on public FDA data. Not affiliated with "
           "or endorsed by Novartis. Adverse event reports do not prove a drug caused the event.")

try:
    # ---------- KPIs ----------
    with st.spinner("Loading FDA data..."):
        n_company = c_total(company_q)
        n_serious = c_total(fda.build_event_search(manufacturer=manufacturer, start=START, end=END, serious=True))
        n_death = c_total(fda.build_event_search(manufacturer=manufacturer, start=START, end=END, death=True))
        n_all = c_total(universe_q)

    if n_company == 0:
        st.warning("No reports found. Check the manufacturer name or widen the year range.")
        st.stop()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Adverse event reports", f"{n_company:,}")
    k2.metric("Serious", f"{n_serious / n_company:.1%}")
    k3.metric("Reports involving death", f"{n_death:,}")
    k4.metric("Share of all FAERS reports", f"{n_company / max(n_all, 1):.2%}")

    tab_trend, tab_drugs, tab_signal, tab_label, tab_about = st.tabs(
        ["📈 Trend & anomalies", "💊 Drugs & reactions", "🚨 Signal detection",
         "📄 Ask the label", "ℹ️ About"])

    # ---------- Trend ----------
    with tab_trend:
        z = st.slider("Anomaly threshold (z-score)", 1.5, 4.0, 2.0, 0.5)
        monthly = flag_anomalies(monthly_series(c_count("receivedate", company_q)), z_threshold=z)
        fig = go.Figure()
        fig.add_scatter(x=monthly["month"], y=monthly["reports"], mode="lines",
                        name="Reports", line=dict(color=ACCENT, width=2))
        fig.add_scatter(x=monthly["month"], y=monthly["baseline"], mode="lines",
                        name="12-month baseline", line=dict(color="gray", dash="dot"))
        spikes = monthly[monthly["anomaly"]]
        fig.add_scatter(x=spikes["month"], y=spikes["reports"], mode="markers",
                        name="Anomaly", marker=dict(color=ALERT, size=10))
        fig.update_layout(height=420, yaxis_title="Reports per month", xaxis_title=None,
                          legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
        st.caption("A month is flagged when its count is more than the chosen number of "
                   "standard deviations above the previous 12 months.")
        if not spikes.empty:
            st.dataframe(spikes[["month", "reports", "baseline", "z_score"]].round({"baseline": 1, "z_score": 1}),
                         hide_index=True, width="stretch")

    # ---------- Drugs & reactions ----------
    own_brands = set(c_brands(manufacturer))
    brand_counts = pd.DataFrame(c_count(BRAND_FIELD, company_q, 1000))
    if own_brands and not brand_counts.empty:
        brand_counts = brand_counts[brand_counts["term"].str.upper().isin(own_brands)]
    brand_list = brand_counts["term"].tolist() if not brand_counts.empty else []

    with tab_drugs:
        left, right = st.columns(2)
        with left:
            st.subheader("Most-reported drugs")
            top = brand_counts.head(15).iloc[::-1]
            st.plotly_chart(px.bar(top, x="count", y="term", orientation="h",
                                   color_discrete_sequence=[ACCENT],
                                   labels={"count": "Reports", "term": ""}).update_layout(height=480),
                            width="stretch")
        with right:
            st.subheader("Most-reported reactions")
            rx = pd.DataFrame(c_count(REACTION_FIELD, company_q, 15))
            if not rx.empty:
                rx["term"] = rx["term"].str.title()
                st.plotly_chart(px.bar(rx.iloc[::-1], x="count", y="term", orientation="h",
                                       color_discrete_sequence=[ACCENT],
                                       labels={"count": "Reports", "term": ""}).update_layout(height=480),
                                width="stretch")
        st.caption("Drug list is limited to brands the FDA label database lists under this "
                   "manufacturer, so other drugs patients were taking are excluded.")

    # ---------- Signal detection ----------
    with tab_signal:
        st.write("Which reactions are reported **unusually often** for one drug compared with "
                 "every other drug in FAERS? Measured with the Proportional Reporting Ratio (PRR).")
        if not brand_list:
            st.info("No drugs found for this manufacturer.")
        else:
            brand = st.selectbox("Drug", brand_list, key="signal_brand")
            brand_q = fda.build_event_search(brand=brand, start=START, end=END)
            with st.spinner(f"Computing signals for {brand}..."):
                table = prr_table(c_count(REACTION_FIELD, brand_q, 1000),
                                  c_count(REACTION_FIELD, universe_q, 1000),
                                  c_total(brand_q), n_all)
            n_sig = int(table["signal"].sum())
            st.metric(f"Signals for {brand}", n_sig, help="PRR ≥ 2, at least 3 cases, chi-square ≥ 4")
            sig = table[table["signal"]].head(15)
            if not sig.empty:
                fig = go.Figure(go.Bar(
                    x=sig["prr"][::-1], y=sig["reaction"][::-1], orientation="h",
                    marker_color=ALERT,
                    error_x=dict(type="data", symmetric=False,
                                 array=(sig["ci_high"] - sig["prr"])[::-1],
                                 arrayminus=(sig["prr"] - sig["ci_low"])[::-1])))
                fig.add_vline(x=2, line_dash="dot", line_color="gray")
                fig.update_layout(height=480, xaxis_title="PRR (95% CI)", xaxis_type="log")
                st.plotly_chart(fig, width="stretch")
            st.dataframe(table.round(2), hide_index=True, width="stretch")
            with st.expander("How PRR works"):
                st.markdown(
                    "PRR = (share of this drug's reports with the reaction) ÷ "
                    "(share of all other drugs' reports with the reaction). "
                    "A PRR of 3 means the reaction appears 3× more often for this drug. "
                    "Signal criteria follow Evans et al. (2001): PRR ≥ 2, ≥ 3 cases, χ² ≥ 4. "
                    "A signal is a hypothesis to investigate, not proof of harm.")

    # ---------- Ask the label ----------
    with tab_label:
        if not brand_list:
            st.info("No drugs found for this manufacturer.")
        else:
            brand = st.selectbox("Drug", brand_list, key="label_brand")
            label = c_label(brand)
            if not label:
                st.warning("No FDA label found for this drug.")
            else:
                if "boxed_warning" in label:
                    st.error("**Boxed warning:** " + label["boxed_warning"][:600] + "...")
                q = st.text_input("Ask a question about this drug's label",
                                  placeholder="What are the most common side effects?")
                if q:
                    passages = label_qa.retrieve(label_qa.chunk_label(label), q)
                    if not passages:
                        st.write("Nothing in the label matched that question.")
                    else:
                        ans = label_qa.answer(brand, q, passages) if label_qa.llm_available() else None
                        if ans:
                            st.markdown(ans)
                        else:
                            st.caption("No LLM key set, so showing the most relevant label passages.")
                        for i, p in enumerate(passages, 1):
                            with st.expander(f"[{i}] {p['section']} (relevance {p['score']:.2f})"):
                                st.write(p["text"])

    # ---------- About ----------
    with tab_about:
        st.markdown("""
**Data**: [openFDA](https://open.fda.gov) FDA Adverse Event Reporting System (FAERS) and FDA drug labels.

**Methods**
- Monthly report trend with a trailing 12-month z-score to flag spikes
- Disproportionality analysis (PRR with 95% CI and Yates chi-square) for drug–reaction signals
- Retrieval-augmented Q&A over the official label (TF-IDF retrieval + optional LLM)

**Limitations**: FAERS is voluntary reporting, so counts reflect reporting behavior
(news, lawsuits, new launches) as well as safety. Reports can be duplicated, and a report
does not establish that the drug caused the event.
""")

except (fda.OpenFDAError, requests.RequestException) as e:
    st.error(f"Could not load FDA data: {e}")
