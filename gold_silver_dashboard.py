"""
Gold & Silver Forecast + Allocation Dashboard
---------------------------------------------
Install :  pip install streamlit pandas numpy plotly
Run     :  streamlit run gold_silver_dashboard.py

Method  : historical log-returns -> mean & covariance -> Monte Carlo simulation
          (correlated gold/silver) + mean-variance allocation tuned by a risk slider.
NOTE    : Projections are scenarios from past data, NOT guarantees. Not financial advice.
"""

import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Gold & Silver Planner", layout="wide")
st.title("🥇🥈 Gold & Silver Forecast and Allocation Dashboard")

# ------------------------------------------------------------------ SIDEBAR
st.sidebar.header("1. Upload dataset")
file = st.sidebar.file_uploader("CSV or Excel with Date, Gold, Silver prices", type=["csv", "xlsx"])
use_demo = st.sidebar.checkbox("Use demo (synthetic) data instead", value=file is None)

st.sidebar.header("2. Your plan")
invest = st.sidebar.number_input("Investment amount (₹)", min_value=1000, value=100000, step=5000)
years = st.sidebar.slider("Horizon (years)", 1, 20, 5)
risk = st.sidebar.slider("Risk level (1 = safe, 10 = aggressive)", 1, 10, 5)
haircut = st.sidebar.slider("Conservative haircut on past returns (%)", 0, 80, 20,
                            help="Past returns rarely repeat fully. Higher = more cautious forecast.")
n_sims = st.sidebar.select_slider("Simulations", [1000, 2000, 5000], value=2000)


# ------------------------------------------------------------------ DATA
def demo_data():
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2014-01-01", periods=2800)
    cov = np.array([[0.011 ** 2, 0.7 * 0.011 * 0.019], [0.7 * 0.011 * 0.019, 0.019 ** 2]])
    r = rng.multivariate_normal([0.0003, 0.00025], cov, size=len(dates))
    p = np.exp(np.cumsum(r, axis=0)) * np.array([1250, 18])
    return pd.DataFrame({"Date": dates, "Gold": p[:, 0], "Silver": p[:, 1]})


def parse_date(v):
    """Handles 2020-01-31, 31/01/2020, 1960M01 (World Bank), 2020Q1."""
    t = str(v).strip()
    m = re.fullmatch(r"(\d{4})M(\d{1,2})", t)
    if m:
        return pd.Timestamp(int(m.group(1)), int(m.group(2)), 1)
    m = re.fullmatch(r"(\d{4})Q([1-4])", t)
    if m:
        return pd.Timestamp(int(m.group(1)), 3 * int(m.group(2)) - 2, 1)
    return pd.to_datetime(t, errors="coerce", dayfirst=True)


def load_smart(f):
    """Reads CSV/Excel even if there are title rows or a 2-row header above the data."""
    f.seek(0)
    raw = pd.read_csv(f, header=None) if f.name.lower().endswith(".csv") else pd.read_excel(f, header=None)
    start = None
    for i in range(len(raw)):
        if (raw.shape[1] >= 3 and pd.notna(parse_date(raw.iat[i, 0]))
                and pd.to_numeric(raw.iloc[i, 1:], errors="coerce").notna().sum() >= 2):
            start = i
            break
    if start is None:
        f.seek(0)
        return pd.read_csv(f) if f.name.lower().endswith(".csv") else pd.read_excel(f)
    names = []
    for j in range(raw.shape[1]):
        parts = [str(raw.iat[r, j]).strip() for r in range(max(0, start - 2), start) if pd.notna(raw.iat[r, j])]
        names.append("Date" if j == 0 else (" ".join(parts) or f"Column {j}"))
    body = raw.iloc[start:].reset_index(drop=True)
    body.columns = names
    return body


if use_demo or file is None:
    raw = demo_data()
    st.info("Showing DEMO data. Upload your own file in the sidebar for real results.")
else:
    raw = load_smart(file)

st.subheader("Dataset")
cols = list(raw.columns)


def guess(word, default):
    for i, c in enumerate(cols):
        if word in str(c).lower():
            return i
    return min(default, len(cols) - 1)


c1, c2, c3 = st.columns(3)
date_col = c1.selectbox("Date column", cols, index=0)
gold_col = c2.selectbox("Gold price column", cols, index=guess("gold", 1))
silver_col = c3.selectbox("Silver price column", cols, index=guess("silver", 2))

df = raw[[date_col, gold_col, silver_col]].copy()
df.columns = ["Date", "Gold", "Silver"]
df["Date"] = df["Date"].apply(parse_date)
for c in ["Gold", "Silver"]:
    df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")
df = df.dropna().sort_values("Date")
df = df[(df.Gold > 0) & (df.Silver > 0)].reset_index(drop=True)

if len(df) < 24:
    st.error("Need at least ~24 valid rows of data. Check column selection / file format.")
    st.stop()

# Optional range filter (does not alter any values, only which years are used)
y0, y1 = int(df.Date.dt.year.min()), int(df.Date.dt.year.max())
st.sidebar.header("3. Data range")
start_year = st.sidebar.slider(
    "Use data from year", y0, y1 - 1, min(max(1990, y0), y1 - 1),
    help="Gold was fixed at $35 until 1971, which makes very old data unrepresentative. "
         "Move to the far left to use every row.")
df = df[df.Date.dt.year >= start_year].reset_index(drop=True)
if len(df) < 24:
    st.error("Too few rows in the selected year range. Move the start year earlier.")
    st.stop()

with st.expander("Preview data"):
    st.dataframe(df.tail(20), width="stretch")

# ------------------------------------------------------------------ STATS
step_days = df["Date"].diff().dt.days.median()
ppy = 365.25 / step_days                      # periods per year in the data
logret = np.log(df[["Gold", "Silver"]]).diff().dropna()
mean_step = logret.mean().values * (1 - haircut / 100)
cov_step = logret.cov().values

ann_ret = mean_step * ppy
ann_vol = np.sqrt(np.diag(cov_step) * ppy)
corr = logret.corr().iloc[0, 1]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Gold: yearly return (adj.)", f"{ann_ret[0]*100:.1f}%", f"vol {ann_vol[0]*100:.1f}%")
m2.metric("Silver: yearly return (adj.)", f"{ann_ret[1]*100:.1f}%", f"vol {ann_vol[1]*100:.1f}%")
m3.metric("Gold–Silver correlation", f"{corr:.2f}")
m4.metric("Data points", f"{len(df):,}")

fig = go.Figure()
fig.add_trace(go.Scatter(x=df.Date, y=df.Gold / df.Gold.iloc[0] * 100, name="Gold (rebased 100)"))
fig.add_trace(go.Scatter(x=df.Date, y=df.Silver / df.Silver.iloc[0] * 100, name="Silver (rebased 100)"))
fig.update_layout(title="Historical performance (rebased to 100)", height=350)
st.plotly_chart(fig, width="stretch")


# ------------------------------------------------------------------ MODEL
def best_weight(risk_level):
    """Risk 1 = minimum-volatility gold/silver mix; Risk 10 = 100% silver (most volatile).
    Levels in between target volatility spread evenly between those two extremes."""
    cov_a = cov_step * ppy
    grid = np.linspace(0, 1, 101)                         # gold weight
    vol = np.array([np.sqrt(np.array([g, 1 - g]) @ cov_a @ np.array([g, 1 - g])) for g in grid])
    w_min = grid[vol.argmin()]                            # safest mix
    sel = grid <= w_min                                   # moving from safest mix toward all-silver
    target = np.interp(risk_level, [1, 10], [vol.min(), vol[0]])
    return float(grid[sel][np.abs(vol[sel] - target).argmin()])


def simulate(w_gold, yrs, n, seed=42):
    rng = np.random.default_rng(seed)
    steps = max(1, int(round(yrs * ppy)))
    draws = rng.multivariate_normal(mean_step, cov_step, size=(n, steps))
    simple = np.exp(draws) - 1
    port = simple @ np.array([w_gold, 1 - w_gold])
    growth = np.cumprod(1 + port, axis=1)
    return draws, growth, steps


w_gold = best_weight(risk)
w_silver = 1 - w_gold
draws, growth, steps = simulate(w_gold, years, n_sims)
final = invest * growth[:, -1]
p10, p50, p90 = np.percentile(final, [10, 50, 90])
cagr = (p50 / invest) ** (1 / years) - 1
prob_loss = (final < invest).mean() * 100

# ------------------------------------------------------------------ OUTPUT
st.header(f"Result for risk level {risk} over {years} year(s)")
a, b = st.columns([1, 2])
with a:
    pie = go.Figure(go.Pie(labels=["Gold", "Silver"], values=[w_gold, w_silver], hole=.5,
                           marker_colors=["#D4AF37", "#A8A9AD"]))
    pie.update_layout(title="Suggested allocation", height=320)
    st.plotly_chart(pie, width="stretch")
    st.metric("Gold", f"{w_gold*100:.0f}%  (₹{invest*w_gold:,.0f})")
    st.metric("Silver", f"{w_silver*100:.0f}%  (₹{invest*w_silver:,.0f})")

with b:
    k1, k2, k3 = st.columns(3)
    k1.metric("Pessimistic (10th pct)", f"₹{p10:,.0f}")
    k2.metric("Expected (median)", f"₹{p50:,.0f}", f"{cagr*100:.1f}% / yr")
    k3.metric("Optimistic (90th pct)", f"₹{p90:,.0f}")
    st.metric("Chance of ending below invested amount", f"{prob_loss:.0f}%")

    t = np.arange(1, steps + 1) / ppy
    paths = invest * growth
    q = np.percentile(paths, [10, 50, 90], axis=0)
    fan = go.Figure()
    fan.add_trace(go.Scatter(x=t, y=q[2], line=dict(width=0), showlegend=False))
    fan.add_trace(go.Scatter(x=t, y=q[0], fill="tonexty", line=dict(width=0),
                             name="10–90% range", fillcolor="rgba(100,150,250,0.25)"))
    fan.add_trace(go.Scatter(x=t, y=q[1], name="Median", line=dict(color="royalblue")))
    fan.add_hline(y=invest, line_dash="dot", annotation_text="Invested")
    fan.update_layout(title="Portfolio value forecast", xaxis_title="Years", yaxis_title="₹", height=330)
    st.plotly_chart(fan, width="stretch")

# Year-by-year table
rows = []
for y in range(1, years + 1):
    idx = min(int(round(y * ppy)) - 1, steps - 1)
    v = invest * growth[:, idx]
    lo, md, hi = np.percentile(v, [10, 50, 90])
    rows.append({"Year": y, "Pessimistic ₹": round(lo), "Expected ₹": round(md), "Optimistic ₹": round(hi),
                 "Expected gain %": round((md / invest - 1) * 100, 1)})
st.subheader("How much you get, year by year")
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

# Individual price forecast
st.subheader("Individual price forecast (median and 10–90% range)")
g_col, s_col = st.columns(2)
for col, name, i, last in [(g_col, "Gold", 0, df.Gold.iloc[-1]), (s_col, "Silver", 1, df.Silver.iloc[-1])]:
    price = last * np.exp(np.cumsum(draws[:, :, i], axis=1))
    lo, md, hi = np.percentile(price, [10, 50, 90], axis=0)
    f = go.Figure()
    f.add_trace(go.Scatter(x=t, y=hi, line=dict(width=0), showlegend=False))
    f.add_trace(go.Scatter(x=t, y=lo, fill="tonexty", line=dict(width=0), name="10–90%",
                           fillcolor="rgba(212,175,55,0.25)" if i == 0 else "rgba(150,150,160,0.3)"))
    f.add_trace(go.Scatter(x=t, y=md, name="Median"))
    f.update_layout(title=f"{name}: now {last:,.2f} → median {md[-1]:,.2f} in {years}y",
                    xaxis_title="Years", height=320)
    col.plotly_chart(f, width="stretch")

# Risk ladder
st.header("What happens when you change the risk level?")
ladder = []
for r in range(1, 11):
    wg = best_weight(r)
    _, gr, _ = simulate(wg, years, 1000, seed=7)
    fv = invest * gr[:, -1]
    lo, md, hi = np.percentile(fv, [10, 50, 90])
    ladder.append({"Risk": r, "Gold %": round(wg * 100), "Silver %": round((1 - wg) * 100),
                   "Pessimistic ₹": round(lo), "Expected ₹": round(md), "Optimistic ₹": round(hi),
                   "Expected CAGR %": round(((md / invest) ** (1 / years) - 1) * 100, 1),
                   "Chance of loss %": round((fv < invest).mean() * 100)})
lad = pd.DataFrame(ladder)
st.dataframe(lad, width="stretch", hide_index=True)
rf = go.Figure()
rf.add_trace(go.Bar(x=lad.Risk, y=lad["Expected ₹"], name="Expected"))
rf.add_trace(go.Scatter(x=lad.Risk, y=lad["Pessimistic ₹"], name="Pessimistic", mode="lines+markers"))
rf.add_trace(go.Scatter(x=lad.Risk, y=lad["Optimistic ₹"], name="Optimistic", mode="lines+markers"))
rf.update_layout(title="Outcome vs risk level", xaxis_title="Risk level", height=350)
st.plotly_chart(rf, width="stretch")

# ------------------------------------------------------------------ BACKTEST
st.header("Accuracy check: model vs. what really happened")
bt_years = st.slider("Hide the last N years, predict them, then compare with actual prices", 1, 10, 3, key="bt")
cut = df.Date.iloc[-1] - pd.DateOffset(years=bt_years)
train, test = df[df.Date <= cut], df[df.Date > cut].reset_index(drop=True)
if len(train) < 24 or len(test) < 2:
    st.warning("Not enough data for this backtest window. Reduce N or move the start year earlier.")
else:
    lr = np.log(train[["Gold", "Silver"]]).diff().dropna()
    mu, cv = lr.mean().values * (1 - haircut / 100), lr.cov().values
    dd = np.random.default_rng(3).multivariate_normal(mu, cv, size=(1000, len(test)))
    sim = train[["Gold", "Silver"]].iloc[-1].values * np.exp(np.cumsum(dd, axis=1))
    st.caption(f"Model trained only on data up to {cut:%Y-%m-%d}, then asked to forecast {len(test)} later points.")
    for col, (i, name) in zip(st.columns(2), enumerate(["Gold", "Silver"])):
        lo, md, hi = np.percentile(sim[:, :, i], [10, 50, 90], axis=0)
        act = test[name].values
        mape = np.mean(np.abs(md - act) / act) * 100
        inside = np.mean((act >= lo) & (act <= hi)) * 100
        end_err = (md[-1] / act[-1] - 1) * 100
        f = go.Figure()
        f.add_trace(go.Scatter(x=test.Date, y=hi, line=dict(width=0), showlegend=False))
        f.add_trace(go.Scatter(x=test.Date, y=lo, fill="tonexty", line=dict(width=0), name="Model 10–90%",
                               fillcolor="rgba(100,150,250,0.25)"))
        f.add_trace(go.Scatter(x=test.Date, y=md, name="Model median", line=dict(dash="dash")))
        f.add_trace(go.Scatter(x=test.Date, y=act, name="Actual", line=dict(color="black")))
        f.update_layout(title=f"{name}: predicted vs actual", height=330)
        col.plotly_chart(f, width="stretch")
        col.metric(f"{name} avg error (MAPE)", f"{mape:.1f}%", f"final-point error {end_err:+.1f}%", delta_color="off")
        col.metric(f"{name} actual inside 10–90% band", f"{inside:.0f}%",
                   help="A well-calibrated model should be near 80%.")

st.caption("⚠️ Educational tool. Forecasts assume future behaves like the past (normally distributed returns), "
           "which markets often violate. Not financial advice; consult a registered advisor before investing.")