"""
CAMP-Lit recurrence risk calculator (research use only).

Estimates the risk of recurrence outside the bladder after radical nephroureterectomy
for upper tract urothelial carcinoma, with death as a competing event.

Setup (once):   pip install streamlit pandas numpy altair
Run:            streamlit run app.py
Needs camplit_risk_grid.csv.gz (made by build_grid.py) in the same folder.
"""
from pathlib import Path

import numpy as np
import pandas as pd

GRID_FILE = Path(__file__).with_name("camplit_risk_grid.csv.gz")
HORIZONS = [12, 24, 36]
KEYS = ["pT_ordinal", "pN_pos", "high_grade", "lvi", "margin_positive",
        "multifocal", "ureter_involved", "cis", "sessile_architecture"]


def load_grid(path=GRID_FILE):
    return pd.read_csv(path).set_index(KEYS + ["age"]).sort_index()


def predict(grid, age, **x):
    """Risks (%) for one patient. x holds the nine coded predictors (unknown = -1).
    Age is rounded to the nearest year (30 to 95)."""
    sub = grid.loc[tuple(x[k] for k in KEYS)]           # rows for all grid ages
    age = int(np.clip(round(age), sub.index.min(), sub.index.max()))
    return {h: float(sub.loc[age, f"risk_{h}m"]) for h in HORIZONS}


FLIPS = [("high_grade", "low grade", "high grade"),
         ("margin_positive", "negative margin", "positive margin"),
         ("lvi", "no LVI", "LVI present"),
         ("multifocal", "unifocal tumour", "multifocal tumour"),
         ("cis", "no CIS", "CIS present")]
DEV_AVG_24 = 18.3   # 2-yr cumulative incidence in the development cohort (Table 1)
ZONES = [(0, 10, "Low", "#c6dbef"), (10, 20, "Intermediate", "#fdae6b"), (20, 100, "High", "#d94801")]


def what_if(grid, age, x):
    """24-mo risk change (percentage points) if each yes/no finding were the other way."""
    base = predict(grid, age, **x)[24]
    rows = []
    for k, lo, hi in FLIPS:
        y = dict(x); y[k] = 1 - x[k]
        new = predict(grid, age, **y)[24]
        rows.append({"finding": f"If {hi if y[k] else lo}", "change": round(new - base, 1), "risk": round(new, 1)})
    return pd.DataFrame(rows).sort_values("change")


def curve_chart(r):
    import altair as alt
    d = pd.DataFrame({"month": [0] + HORIZONS, "risk": [0.0] + [r[h] for h in HORIZONS]})
    top = max(30.0, d.risk.max() * 1.25)
    line = alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=70, filled=True), color="#1f3b73", strokeWidth=3).encode(
        x=alt.X("month:Q", title="Months after surgery", scale=alt.Scale(domain=[0, 36]), axis=alt.Axis(values=[0, 12, 24, 36])),
        y=alt.Y("risk:Q", title="Predicted risk (%)", scale=alt.Scale(domain=[0, top])),
        tooltip=[alt.Tooltip("month:Q", title="Month"), alt.Tooltip("risk:Q", title="Risk (%)", format=".1f")])
    labels = alt.Chart(d[d.month > 0]).mark_text(dy=-14, fontSize=13, color="#1f3b73", fontWeight="bold").encode(
        x="month:Q", y="risk:Q", text=alt.Text("risk:Q", format=".1f"))
    return (line + labels).properties(height=280, title="Predicted risk over time")


def meter_chart(r24):
    import altair as alt
    z = pd.DataFrame([{"start": a, "end": b, "zone": n, "color": c} for a, b, n, c in ZONES])
    xmax = 100 if r24 > 45 else 50
    z["end"] = z["end"].clip(upper=xmax)
    x = alt.X("start:Q", title="Predicted 24-month risk (%)", scale=alt.Scale(domain=[0, xmax]), axis=alt.Axis(values=list(range(0, xmax + 1, 10))))
    bands = alt.Chart(z).mark_bar(height=34).encode(x=x, x2="end:Q",
        color=alt.Color("color:N", scale=None), tooltip=["zone:N"])
    names = alt.Chart(z.assign(mid=(z.start + z.end) / 2)).mark_text(dy=0, fontSize=12, color="#222222").encode(
        x="mid:Q", text="zone:N")
    pt = pd.DataFrame({"v": [r24], "lab": [f"This patient {r24:.1f}%"]})
    marker = alt.Chart(pt).mark_tick(color="black", thickness=4, size=50).encode(x="v:Q")
    plab = alt.Chart(pt).mark_text(dy=-34, fontSize=13, fontWeight="bold").encode(x="v:Q", text="lab:N")
    avg = pd.DataFrame({"v": [DEV_AVG_24], "lab": [f"Cohort average {DEV_AVG_24}%"]})
    amark = alt.Chart(avg).mark_tick(color="#555555", thickness=2, size=50, strokeDash=[4, 3]).encode(x="v:Q")
    alab = alt.Chart(avg).mark_text(dy=32, fontSize=11, color="#555555").encode(x="v:Q", text="lab:N")
    return (bands + names + amark + alab + marker + plab).properties(height=170, title="Where this patient falls")


def whatif_chart(df):
    import altair as alt
    df = df.assign(direction=np.where(df.change >= 0, "Higher risk", "Lower risk"))
    bars = alt.Chart(df).mark_bar().encode(
        y=alt.Y("finding:N", sort=list(df.finding), title=None, axis=alt.Axis(labelLimit=300, labelFontSize=13)),
        x=alt.X("change:Q", title="Change in 24-month risk (percentage points)",
                scale=alt.Scale(domain=[min(df.change.min(), 0) - 6, max(df.change.max(), 0) + 6]), axis=alt.Axis(tickCount=8)),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Higher risk", "Lower risk"], range=["#d94801", "#3b6fb6"]), legend=None),
        tooltip=[alt.Tooltip("finding:N", title="If"), alt.Tooltip("change:Q", title="Change (pp)"), alt.Tooltip("risk:Q", title="New risk (%)")])
    text = alt.Chart(df).mark_text(dx=alt.ExprRef("datum.change >= 0 ? 18 : -18"), fontSize=12).encode(
        y=alt.Y("finding:N", sort=list(df.finding)), x="change:Q", text=alt.Text("change:Q", format="+.1f"))
    return (bars + text).properties(height=46 * len(df), title="If one finding were different")


def risk_group(r24):
    if r24 < 10:
        return "Low (< 10%)"
    if r24 < 20:
        return "Intermediate (10 to 20%)"
    return "High (20% or more)"


def main():
    import streamlit as st

    st.set_page_config(page_title="CAMP-Lit UTUC recurrence risk", layout="centered")
    st.title("CAMP-Lit: risk of recurrence outside the bladder after RNU")
    st.caption("Research tool. Not validated for clinical decisions. "
               "At an external hospital the model under-predicted risk (observed-to-expected 1.28 at 24 months), "
               "so each centre should recalibrate it to local data before use.")

    grid = load_grid()
    yes_no = {"No": 0, "Yes": 1}
    with st.form("patient"):
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age (years)", 30, 95, 70)
            pt = st.selectbox("Pathological T", ["pTa / Tis / T0", "pT1", "pT2", "pT3", "pT4"], index=3)
            pn = st.selectbox("Pathological N", ["pN0", "pN+", "pNx (no lymph node dissection)"], index=0)
            grade = st.radio("Grade", ["Low", "High"], index=1, horizontal=True)
            margin = st.radio("Surgical margin positive", list(yes_no), horizontal=True)
        with c2:
            lvi = st.radio("Lymphovascular invasion", list(yes_no), horizontal=True)
            mf = st.radio("Multifocal tumour", list(yes_no), horizontal=True)
            cis = st.radio("Concomitant carcinoma in situ", list(yes_no), horizontal=True)
            ureter = st.radio("Ureteral involvement", ["No", "Yes", "Unknown"], horizontal=True)
            sessile = st.radio("Sessile architecture", ["No", "Yes", "Unknown"], index=2, horizontal=True)
        go = st.form_submit_button("Estimate risk")

    if go:
        three = {"No": 0, "Yes": 1, "Unknown": -1}
        r = predict(grid, age,
                    pT_ordinal=["pTa / Tis / T0", "pT1", "pT2", "pT3", "pT4"].index(pt),
                    pN_pos={"pN0": 0, "pN+": 1}.get(pn, -1),
                    high_grade=int(grade == "High"), lvi=yes_no[lvi], margin_positive=yes_no[margin],
                    multifocal=yes_no[mf], ureter_involved=three[ureter], cis=yes_no[cis],
                    sessile_architecture=three[sessile])
        st.subheader("Predicted risk of recurrence outside the bladder")
        cols = st.columns(3)
        for col, h in zip(cols, HORIZONS):
            col.metric(f"By {h} months", f"{r[h]:.1f}%")
        st.write(f"**Risk group (24 months):** {risk_group(r[24])}")
        x = dict(pT_ordinal=["pTa / Tis / T0", "pT1", "pT2", "pT3", "pT4"].index(pt),
                 pN_pos={"pN0": 0, "pN+": 1}.get(pn, -1), high_grade=int(grade == "High"), lvi=yes_no[lvi],
                 margin_positive=yes_no[margin], multifocal=yes_no[mf], ureter_involved=three[ureter],
                 cis=yes_no[cis], sessile_architecture=three[sessile])
        st.altair_chart(meter_chart(r[24]), width="stretch", theme=None)
        st.altair_chart(curve_chart(r), width="stretch", theme=None)
        st.altair_chart(whatif_chart(what_if(grid, age, x)), width="stretch", theme=None)
        st.caption("Each bar shows how this patient's 24-month risk would change if that one finding were the "
                   "other way, with everything else kept the same.")
        st.caption("Bladder-only recurrence is not counted. Death before recurrence is treated as a competing event. "
                   "Unknown ureteral involvement or sessile architecture is averaged over its prevalence in the "
                   "development cohort (51.7% and 9.2%).")


if __name__ == "__main__":
    main()
