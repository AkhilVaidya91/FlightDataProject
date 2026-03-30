from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html
from flask_caching import Cache
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False


CAUSE_COLS = {
    "DELAY_DUE_CARRIER": "Carrier",
    "DELAY_DUE_LATE_AIRCRAFT": "Late Aircraft",
    "DELAY_DUE_NAS": "NAS",
    "DELAY_DUE_WEATHER": "Weather",
    "DELAY_DUE_SECURITY": "Security",
}

MILESTONES = {
    "2020-03-13": "COVID-19 travel restrictions",
    "2022-12-27": "Dec 2022 disruption",
    "2023-11-23": "Thanksgiving 2023",
}

CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "flask_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

cache = Cache(
    config={
        "CACHE_TYPE": "filesystem",
        "CACHE_DIR": str(CACHE_DIR),
        "CACHE_DEFAULT_TIMEOUT": 0,
    }
)



def get_data_path() -> Path:
    root = Path(__file__).resolve().parents[1]
    return root / "data" / "flights_sample_3m.csv"



@cache.memoize()
def load_data() -> pd.DataFrame:
    df = pd.read_csv(get_data_path(), parse_dates=["FL_DATE"])

    for col in ["CANCELLED", "DIVERTED"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    numeric_cols = [
        "DEP_DELAY",
        "ARR_DELAY",
        "TAXI_OUT",
        "TAXI_IN",
        "CRS_DEP_TIME",
        "CRS_ARR_TIME",
        "CRS_ELAPSED_TIME",
        "ELAPSED_TIME",
        "AIR_TIME",
        "DISTANCE",
        "DELAY_DUE_CARRIER",
        "DELAY_DUE_WEATHER",
        "DELAY_DUE_NAS",
        "DELAY_DUE_SECURITY",
        "DELAY_DUE_LATE_AIRCRAFT",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in CAUSE_COLS.keys():
        if col in df.columns:
            df[col] = df[col].fillna(0)

    df["YEAR"] = df["FL_DATE"].dt.year
    df["MONTH"] = df["FL_DATE"].dt.month
    df["DAY_NAME"] = df["FL_DATE"].dt.day_name()
    df["DEP_HOUR"] = pd.to_numeric(df["CRS_DEP_TIME"], errors="coerce").floordiv(100).clip(0, 23)
    df["DEP_HOUR"] = df["DEP_HOUR"].astype("Int64")
    df["ARR_DEL15"] = ((df["ARR_DELAY"] >= 15) & (df["CANCELLED"] == 0)).astype(int)
    df["DEP_DEL15"] = ((df["DEP_DELAY"] >= 15) & (df["CANCELLED"] == 0)).astype(int)
    df["ROUTE"] = df["ORIGIN"].astype(str) + "-" + df["DEST"].astype(str)

    return df



def style_fig(fig: go.Figure, height: int = 450) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=40, r=20, t=60, b=40))
    return fig



def kpi_cards(df: pd.DataFrame) -> html.Div:
    operated = df[df["CANCELLED"] == 0]
    otp = operated["ARR_DEL15"].rsub(1).mean() if len(operated) else np.nan
    cancel_rate = df["CANCELLED"].mean() if len(df) else np.nan
    avg_arr_delay = operated["ARR_DELAY"].mean() if len(operated) else np.nan
    flights = len(df)

    wn = df[df["AIRLINE_CODE"] == "WN"]
    wn_operated = wn[wn["CANCELLED"] == 0]
    wn_otp = wn_operated["ARR_DEL15"].rsub(1).mean() if len(wn_operated) else np.nan

    items = [
        ("Total Flights", f"{flights:,}"),
        ("Industry OTP", f"{otp:.1%}" if pd.notna(otp) else "N/A"),
        ("Industry Cancel Rate", f"{cancel_rate:.2%}" if pd.notna(cancel_rate) else "N/A"),
        ("Avg Arrival Delay", f"{avg_arr_delay:.1f} min" if pd.notna(avg_arr_delay) else "N/A"),
        ("Southwest OTP", f"{wn_otp:.1%}" if pd.notna(wn_otp) else "N/A"),
    ]

    return html.Div(
        [
            html.Div(
                [
                    html.Div(title, className="kpi-title"),
                    html.Div(value, className="kpi-value"),
                ],
                className="kpi-card",
            )
            for title, value in items
        ],
        className="kpi-grid",
    )



@cache.memoize()
def fig_daily_volume() -> go.Figure:
    df = load_data()
    daily = df.groupby("FL_DATE", as_index=False).size().rename(columns={"size": "FLIGHTS"})
    fig = px.area(
        daily,
        x="FL_DATE",
        y="FLIGHTS",
        title="Daily Domestic Flight Volume",
        labels={"FL_DATE": "Date", "FLIGHTS": "Flights"},
    )
    for d, txt in MILESTONES.items():
        ts = pd.to_datetime(d)
        if daily["FL_DATE"].min() <= ts <= daily["FL_DATE"].max():
            fig.add_vline(x=ts, line_dash="dash", line_width=1)
            fig.add_annotation(x=ts, y=float(daily["FLIGHTS"].max()), text=txt, showarrow=False, yshift=14)
    fig.update_layout(hovermode="x unified")
    return style_fig(fig)



@cache.memoize()
def fig_recovery_top5() -> go.Figure:
    df = load_data()
    carrier_year = (
        df.groupby(["AIRLINE_CODE", "YEAR"], as_index=False).size().rename(columns={"size": "FLIGHTS"})
    )
    top5 = (
        carrier_year.groupby("AIRLINE_CODE", as_index=False)["FLIGHTS"].sum().nlargest(5, "FLIGHTS")["AIRLINE_CODE"]
    )
    base = (
        carrier_year.query("YEAR == 2019")[["AIRLINE_CODE", "FLIGHTS"]].rename(columns={"FLIGHTS": "BASE_2019"})
    )
    recovery = carrier_year.merge(base, on="AIRLINE_CODE", how="left")
    recovery = recovery[recovery["AIRLINE_CODE"].isin(top5)].dropna(subset=["BASE_2019"])
    recovery["RECOVERY_INDEX"] = 100 * recovery["FLIGHTS"] / recovery["BASE_2019"]

    fig = px.line(
        recovery,
        x="YEAR",
        y="RECOVERY_INDEX",
        color="AIRLINE_CODE",
        markers=True,
        title="Carrier Recovery Index (Top 5 by Volume, 2019 = 100)",
        labels={"YEAR": "Year", "RECOVERY_INDEX": "Recovery Index", "AIRLINE_CODE": "Carrier"},
    )
    fig.add_hline(y=100, line_dash="dot")
    fig.update_layout(hovermode="x unified")
    return style_fig(fig)



@cache.memoize()
def fig_delay_cause_year() -> go.Figure:
    df = load_data()
    cause_year = df.groupby("YEAR", as_index=False)[list(CAUSE_COLS.keys())].sum(min_count=1)
    cause_long = cause_year.melt(id_vars="YEAR", var_name="CAUSE", value_name="MINUTES")
    cause_long["CAUSE"] = cause_long["CAUSE"].map(CAUSE_COLS)

    fig = px.bar(
        cause_long,
        x="YEAR",
        y="MINUTES",
        color="CAUSE",
        title="Total Delay Minutes by Cause and Year",
        labels={"YEAR": "Year", "MINUTES": "Delay Minutes", "CAUSE": "Cause"},
    )
    fig.update_layout(barmode="stack")
    return style_fig(fig)



@cache.memoize()
def fig_diurnal() -> go.Figure:
    df = load_data()
    diurnal = (
        df.query("YEAR in [2019, 2022] and CANCELLED == 0")
        .groupby(["YEAR", "DEP_HOUR"], as_index=False)["ARR_DELAY"]
        .mean()
    )
    fig = px.line(
        diurnal,
        x="DEP_HOUR",
        y="ARR_DELAY",
        color="YEAR",
        markers=True,
        title="Average Arrival Delay by Scheduled Departure Hour (2019 vs 2022)",
        labels={"DEP_HOUR": "Hour", "ARR_DELAY": "Avg Arrival Delay (min)", "YEAR": "Year"},
    )
    fig.add_vrect(x0=18, x1=20, fillcolor="lightgray", opacity=0.25, line_width=0)
    return style_fig(fig)



@cache.memoize()
def fig_seasonality() -> go.Figure:
    df = load_data()
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    heat = (
        df.groupby(["MONTH", "DAY_NAME"], as_index=False)["ARR_DEL15"]
        .mean()
        .rename(columns={"ARR_DEL15": "DELAY_FREQ"})
    )
    heat["DAY_NAME"] = pd.Categorical(heat["DAY_NAME"], categories=day_order, ordered=True)

    pivot = heat.pivot(index="MONTH", columns="DAY_NAME", values="DELAY_FREQ")
    pivot = pivot.reindex(index=range(1, 13), columns=day_order)

    month_names = {
        1: "January",
        2: "February",
        3: "March",
        4: "April",
        5: "May",
        6: "June",
        7: "July",
        8: "August",
        9: "September",
        10: "October",
        11: "November",
        12: "December",
    }

    pivot.index = [month_names[m] for m in pivot.index]
    pivot["Avg (Month)"] = pivot.mean(axis=1)
    avg_row = pivot.mean(axis=0).to_frame().T
    avg_row.index = ["Avg (Weekday)"]
    mat = pd.concat([pivot, avg_row], axis=0)

    fig = px.imshow(
        mat,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        title="Seasonality of Arrival Delays (ARR_DEL15)",
        labels={"x": "Day of Week", "y": "Month", "color": "Delay Frequency"},
    )
    return style_fig(fig, height=560)



@cache.memoize()
def fig_rolling_otp() -> go.Figure:
    df = load_data()
    otp_daily = (
        df.assign(ON_TIME=(df["ARR_DEL15"] == 0).astype(int))
        .groupby(["YEAR", "FL_DATE"], as_index=False)["ON_TIME"]
        .mean()
    )
    otp_daily["OTP_7D"] = otp_daily.groupby("YEAR")["ON_TIME"].transform(lambda s: s.rolling(7, min_periods=3).mean())

    plot_years = [y for y in [2019, 2022, 2023] if y in otp_daily["YEAR"].unique()]
    plot_df = otp_daily[otp_daily["YEAR"].isin(plot_years)].copy()
    plot_df["DAY_OF_YEAR"] = plot_df["FL_DATE"].dt.dayofyear
    plot_df["YEAR_STR"] = plot_df["YEAR"].astype(str)

    fig = px.line(
        plot_df,
        x="DAY_OF_YEAR",
        y="OTP_7D",
        color="YEAR_STR",
        title="Rolling 7-Day On-Time Performance",
        labels={"DAY_OF_YEAR": "Day of Year", "OTP_7D": "On-Time Share", "YEAR_STR": "Year"},
    )
    fig.update_yaxes(tickformat=".0%")
    return style_fig(fig)



@cache.memoize()
def fig_delay_severity() -> go.Figure:
    df = load_data()
    delay_pos = df.loc[(df["CANCELLED"] == 0) & (df["ARR_DELAY"] > 0), "ARR_DELAY"].dropna()
    fig = px.histogram(
        delay_pos.to_frame(name="ARR_DELAY"),
        x="ARR_DELAY",
        nbins=1000,
        title="Distribution of Positive Arrival Delays (Log X Scale)",
        labels={"ARR_DELAY": "Arrival Delay (min)", "count": "Flights"},
    )
    fig.update_xaxes(type="log")
    return style_fig(fig)



@cache.memoize()
def fig_cancel_month() -> go.Figure:
    df = load_data()
    cancel_month = (
        df.groupby(["YEAR", "MONTH"], as_index=False)["CANCELLED"]
        .mean()
        .rename(columns={"CANCELLED": "CANCEL_RATE"})
    )
    fig = px.bar(
        cancel_month,
        x="MONTH",
        y="CANCEL_RATE",
        facet_col="YEAR",
        facet_col_wrap=5,
        title="Monthly Cancellation Rate by Year",
        labels={"MONTH": "Month", "CANCEL_RATE": "Cancellation Rate", "YEAR": "Year"},
    )
    fig.update_yaxes(tickformat=".1%")
    return style_fig(fig, height=500)



@cache.memoize()
def carrier_year_metrics(year: int) -> pd.DataFrame:
    df = load_data()
    year_df = df[df["YEAR"] == year].copy()
    flights = year_df.groupby("AIRLINE_CODE", as_index=False).size().rename(columns={"size": "FLIGHTS"})
    cancel_rate = year_df.groupby("AIRLINE_CODE", as_index=False)["CANCELLED"].mean().rename(columns={"CANCELLED": "CANCEL_RATE"})
    operated = year_df[year_df["CANCELLED"] == 0]
    otp = operated.groupby("AIRLINE_CODE", as_index=False).agg(OTP_RATE=("ARR_DELAY", lambda s: s.dropna().lt(15).mean()))
    out = flights.merge(cancel_rate, on="AIRLINE_CODE", how="left").merge(otp, on="AIRLINE_CODE", how="left")
    out["MARKET_SHARE"] = out["FLIGHTS"] / out["FLIGHTS"].sum()
    names = df[["AIRLINE_CODE", "AIRLINE"]].dropna().drop_duplicates(subset=["AIRLINE_CODE"])
    return out.merge(names, on="AIRLINE_CODE", how="left")



@cache.memoize()
def fig_bubble(year: int) -> go.Figure:
    data = carrier_year_metrics(year).sort_values("FLIGHTS", ascending=False).head(12).copy()
    fig = px.scatter(
        data,
        x="OTP_RATE",
        y="CANCEL_RATE",
        size="FLIGHTS",
        color="AIRLINE_CODE",
        hover_name="AIRLINE",
        hover_data={"FLIGHTS": ":,", "MARKET_SHARE": ":.1%", "OTP_RATE": ":.1%", "CANCEL_RATE": ":.2%"},
        size_max=55,
        title=f"{year} Carrier Benchmark: Market Share vs OTP vs Cancellation",
        labels={"OTP_RATE": "On-Time Arrival Rate", "CANCEL_RATE": "Cancellation Rate"},
    )
    fig.add_vline(x=data["OTP_RATE"].median(), line_dash="dash", line_color="gray")
    fig.add_hline(y=data["CANCEL_RATE"].median(), line_dash="dash", line_color="gray")
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".1%")
    return style_fig(fig)



@cache.memoize()
def fig_rank_slope() -> go.Figure:
    def rank_year(y: int) -> pd.DataFrame:
        ranked = carrier_year_metrics(y).dropna(subset=["OTP_RATE"]).copy()
        ranked["OTP_RANK"] = ranked["OTP_RATE"].rank(ascending=False, method="min")
        return ranked

    rank_2019 = rank_year(2019)
    rank_2023 = rank_year(2023)
    rank_df = rank_2019[["AIRLINE_CODE", "AIRLINE", "OTP_RANK"]].merge(
        rank_2023[["AIRLINE_CODE", "OTP_RANK"]],
        on="AIRLINE_CODE",
        how="inner",
        suffixes=("_2019", "_2023"),
    )
    rank_df["DIRECTION"] = np.where(
        rank_df["OTP_RANK_2023"] < rank_df["OTP_RANK_2019"],
        "Improved",
        np.where(rank_df["OTP_RANK_2023"] > rank_df["OTP_RANK_2019"], "Fell", "Stable"),
    )

    color_map = {"Improved": "#2ca02c", "Fell": "#d62728", "Stable": "#7f7f7f"}
    fig = go.Figure()
    for _, row in rank_df.sort_values("OTP_RANK_2019").iterrows():
        fig.add_trace(
            go.Scatter(
                x=[2019, 2023],
                y=[row["OTP_RANK_2019"], row["OTP_RANK_2023"]],
                mode="lines+markers",
                line=dict(color=color_map[row["DIRECTION"]], width=2),
                marker=dict(size=7),
                name=row["AIRLINE_CODE"],
                hovertemplate=f"{row['AIRLINE']}<br>Year %{{x}}<br>Rank %{{y:.0f}}<extra></extra>",
            )
        )

    fig.update_layout(
        title="Carrier Reliability Ranking: 2019 vs 2023",
        xaxis=dict(tickmode="array", tickvals=[2019, 2023], title="Year"),
        yaxis=dict(autorange="reversed", title="OTP Rank"),
    )
    return style_fig(fig)



@cache.memoize()
def fig_violin_delay() -> go.Figure:
    df = load_data()
    top10 = df["AIRLINE_CODE"].value_counts().head(10).index.tolist()
    violin_df = df[(df["AIRLINE_CODE"].isin(top10)) & (df["CANCELLED"] == 0) & df["ARR_DELAY"].notna()].copy()
    fig = px.violin(
        violin_df,
        x="AIRLINE_CODE",
        y="ARR_DELAY",
        color="AIRLINE_CODE",
        box=True,
        points=False,
        title="Arrival Delay Distribution by Carrier",
        labels={"AIRLINE_CODE": "Carrier", "ARR_DELAY": "Arrival Delay (min)"},
        range_y=[-60, 240],
    )
    fig.update_layout(showlegend=False)
    return style_fig(fig)



@cache.memoize()
def fig_delay_cause_carrier() -> go.Figure:
    df = load_data()
    names = df[["AIRLINE_CODE", "AIRLINE"]].dropna().drop_duplicates(subset=["AIRLINE_CODE"])
    by_carrier = (
        df[df["CANCELLED"] == 0]
        .groupby("AIRLINE_CODE", as_index=False)[list(CAUSE_COLS.keys())]
        .sum(min_count=1)
    )
    by_carrier["TOTAL_DELAY"] = by_carrier[list(CAUSE_COLS.keys())].sum(axis=1)
    by_carrier = by_carrier.sort_values("TOTAL_DELAY", ascending=False).head(6)
    by_carrier = by_carrier.merge(names, on="AIRLINE_CODE", how="left")

    long = by_carrier.melt(
        id_vars=["AIRLINE_CODE", "AIRLINE", "TOTAL_DELAY"],
        var_name="CAUSE",
        value_name="MINUTES",
    )
    long["CAUSE"] = long["CAUSE"].map(CAUSE_COLS)

    fig = px.bar(
        long,
        x="AIRLINE",
        y="MINUTES",
        color="CAUSE",
        title="Delay Cause Attribution by Carrier",
        labels={"AIRLINE": "Carrier", "MINUTES": "Delay Minutes", "CAUSE": "Cause"},
    )
    fig.update_layout(barmode="stack", barnorm="percent")
    fig.update_yaxes(tickformat=".0%")
    return style_fig(fig)



@cache.memoize()
def fig_monthly_top10() -> go.Figure:
    df = load_data()
    top10 = df["AIRLINE_CODE"].value_counts().head(10).index.tolist()
    names = (
        df[["AIRLINE_CODE", "AIRLINE"]]
        .dropna()
        .drop_duplicates(subset=["AIRLINE_CODE"])
        .set_index("AIRLINE_CODE")["AIRLINE"]
        .to_dict()
    )
    monthly = (
        df[df["AIRLINE_CODE"].isin(top10)]
        .assign(MONTH_START=df["FL_DATE"].dt.to_period("M").dt.to_timestamp())
        .groupby(["AIRLINE_CODE", "MONTH_START"], as_index=False)
        .size()
        .rename(columns={"size": "FLIGHTS"})
    )

    fig = make_subplots(rows=2, cols=5, subplot_titles=[names.get(c, c) for c in top10], shared_xaxes=True)
    for i, carrier in enumerate(top10):
        row = i // 5 + 1
        col = i % 5 + 1
        src = monthly[monthly["AIRLINE_CODE"] == carrier]
        fig.add_trace(
            go.Scatter(
                x=src["MONTH_START"],
                y=src["FLIGHTS"],
                mode="lines",
                line=dict(width=2),
                showlegend=False,
                hovertemplate="%{x|%b %Y}<br>Flights %{y:,}<extra></extra>",
            ),
            row=row,
            col=col,
        )

    fig.update_layout(title="Monthly Flight Volume for Top 10 Carriers", template="plotly_white", height=650)
    return fig



@cache.memoize()
def fig_intensity_scatter() -> go.Figure:
    df = load_data()
    carrier_daily = df.groupby(["AIRLINE_CODE", "FL_DATE"], as_index=False).size().rename(columns={"size": "DAILY_FLIGHTS"})
    util_df = carrier_daily.groupby("AIRLINE_CODE", as_index=False).agg(
        AVG_DAILY_FLIGHTS=("DAILY_FLIGHTS", "mean"), TOTAL_FLIGHTS=("DAILY_FLIGHTS", "sum")
    )
    taxi_df = df[df["CANCELLED"] == 0].groupby("AIRLINE_CODE", as_index=False).agg(AVG_TAXI_OUT=("TAXI_OUT", "mean"))
    names = df[["AIRLINE_CODE", "AIRLINE"]].dropna().drop_duplicates(subset=["AIRLINE_CODE"])
    scatter_df = util_df.merge(taxi_df, on="AIRLINE_CODE", how="inner").merge(names, on="AIRLINE_CODE", how="left")

    fig = px.scatter(
        scatter_df,
        x="AVG_DAILY_FLIGHTS",
        y="AVG_TAXI_OUT",
        size="TOTAL_FLIGHTS",
        color="AIRLINE_CODE",
        hover_name="AIRLINE",
        hover_data={"AVG_DAILY_FLIGHTS": ":.1f", "AVG_TAXI_OUT": ":.1f", "TOTAL_FLIGHTS": ":,"},
        size_max=40,
        title="Operational Intensity Proxy vs Average Taxi-Out Time",
        labels={"AVG_DAILY_FLIGHTS": "Avg Daily Flights", "AVG_TAXI_OUT": "Average Taxi-Out (min)"},
    )
    fig.add_vline(x=scatter_df["AVG_DAILY_FLIGHTS"].median(), line_dash="dash", line_color="gray")
    fig.add_hline(y=scatter_df["AVG_TAXI_OUT"].median(), line_dash="dash", line_color="gray")
    return style_fig(fig)



@cache.memoize()
def fig_airport_heatmap() -> go.Figure:
    df = load_data()
    heat_df = df[df["DEP_HOUR"].notna()].copy()
    heat_df["DEP_HOUR"] = heat_df["DEP_HOUR"].astype(int)
    top_airports = heat_df["ORIGIN"].value_counts().head(10).index.tolist()
    airport_heat = (
        heat_df[heat_df["ORIGIN"].isin(top_airports) & heat_df["DEP_HOUR"].between(6, 23)]
        .groupby(["ORIGIN", "DEP_HOUR"], as_index=False)["TAXI_OUT"]
        .mean()
        .pivot(index="ORIGIN", columns="DEP_HOUR", values="TAXI_OUT")
    )
    airport_heat = airport_heat.reindex(index=top_airports, columns=range(6, 24))
    fig = px.imshow(
        airport_heat,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        title="Mean Taxi-Out Time by Airport and Departure Hour",
        labels={"x": "Departure Hour", "y": "Origin Airport", "color": "Taxi-Out (min)"},
    )
    return style_fig(fig)



@cache.memoize()
def fig_hub_delay() -> go.Figure:
    df = load_data()
    airport_volume = df.groupby("ORIGIN", as_index=False).size().rename(columns={"size": "FLIGHTS"})
    major_airports = airport_volume.nlargest(25, "FLIGHTS")["ORIGIN"]

    hub_delay = (
        df[(df["ORIGIN"].isin(major_airports)) & (df["CANCELLED"] == 0)]
        .groupby("ORIGIN", as_index=False)
        .agg(DELAY_GENERATION_RATE=("DEP_DELAY", "mean"), FLIGHTS=("FL_DATE", "size"))
    )

    dom_carrier = (
        df[df["ORIGIN"].isin(major_airports)]
        .groupby(["ORIGIN", "AIRLINE_CODE"], as_index=False)
        .size()
        .sort_values(["ORIGIN", "size"], ascending=[True, False])
        .drop_duplicates(subset=["ORIGIN"])
        .rename(columns={"AIRLINE_CODE": "DOMINANT_CARRIER"})
    )

    hub_delay = hub_delay.merge(dom_carrier[["ORIGIN", "DOMINANT_CARRIER"]], on="ORIGIN", how="left")
    hub_delay = hub_delay.sort_values("DELAY_GENERATION_RATE", ascending=True)

    fig = px.bar(
        hub_delay,
        x="DELAY_GENERATION_RATE",
        y="ORIGIN",
        orientation="h",
        color="DOMINANT_CARRIER",
        title="Hub Delay Generation Index (Top 25 Origins by Volume)",
        labels={"DELAY_GENERATION_RATE": "Mean Departure Delay (min)", "ORIGIN": "Origin Airport"},
        hover_data={"FLIGHTS": ":,"},
    )
    return style_fig(fig, height=800)



@cache.memoize()
def fig_hub_sankey() -> go.Figure:
    df = load_data()
    top_hubs = ["ATL", "ORD", "DFW", "DEN", "LAX"]
    hub_pairs = df[(df["ORIGIN"].isin(top_hubs)) & (df["DEST"].isin(top_hubs)) & (df["ORIGIN"] != df["DEST"])].copy()

    hub_flow = (
        hub_pairs.groupby(["ORIGIN", "DEST"], as_index=False)
        .agg(FLIGHTS=("FL_DATE", "size"), ARR_DELAY_SHARE=("ARR_DEL15", "mean"))
    )
    hub_flow = hub_flow[hub_flow["FLIGHTS"] >= 200]

    node_idx = {hub: i for i, hub in enumerate(top_hubs)}

    def delay_to_rgba(p: float) -> str:
        p = float(np.clip(p, 0, 1))
        r = int(255 * p)
        g = int(180 * (1 - p))
        b = 70
        return f"rgba({r},{g},{b},0.70)"

    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                node=dict(label=top_hubs, pad=18, thickness=18),
                link=dict(
                    source=hub_flow["ORIGIN"].map(node_idx).tolist(),
                    target=hub_flow["DEST"].map(node_idx).tolist(),
                    value=hub_flow["FLIGHTS"].tolist(),
                    color=[delay_to_rgba(p) for p in hub_flow["ARR_DELAY_SHARE"]],
                    customdata=hub_flow["ARR_DELAY_SHARE"],
                    hovertemplate=(
                        "%{source.label} -> %{target.label}<br>Flights: %{value:,}"
                        "<br>Delay Share (15+): %{customdata:.1%}<extra></extra>"
                    ),
                ),
            )
        ]
    )
    fig.update_layout(title="Hub-to-Hub Flight Flow and Delay Transfer", template="plotly_white", height=600)
    return fig



@cache.memoize()
def fig_worst_routes() -> go.Figure:
    df = load_data()
    route_stats = (
        df.groupby("ROUTE", as_index=False)
        .agg(FLIGHTS=("FL_DATE", "size"), CANCELLATION_RATE=("CANCELLED", "mean"))
    )
    route_stats = route_stats[route_stats["FLIGHTS"] >= 300]

    cancelled = df[df["CANCELLED"] == 1].copy()
    cancel_map = {"A": "Carrier", "B": "Weather", "C": "NAS", "D": "Security"}
    cancelled["CANCELLATION_CLASS"] = cancelled["CANCELLATION_CODE"].map(cancel_map).fillna("Unknown")

    dom = (
        cancelled.groupby(["ROUTE", "CANCELLATION_CLASS"], as_index=False)
        .size()
        .sort_values(["ROUTE", "size"], ascending=[True, False])
        .drop_duplicates(subset=["ROUTE"])
    )

    worst = (
        route_stats.merge(dom[["ROUTE", "CANCELLATION_CLASS"]], on="ROUTE", how="left")
        .fillna({"CANCELLATION_CLASS": "Unknown"})
        .nlargest(10, "CANCELLATION_RATE")
        .sort_values("CANCELLATION_RATE", ascending=True)
    )

    fig = px.bar(
        worst,
        x="CANCELLATION_RATE",
        y="ROUTE",
        orientation="h",
        color="CANCELLATION_CLASS",
        title="Top 10 Worst Routes by Cancellation Probability",
        labels={"CANCELLATION_RATE": "Cancellation Probability", "ROUTE": "Route", "CANCELLATION_CLASS": "Dominant Cause"},
        hover_data={"FLIGHTS": ":,"},
    )
    fig.update_xaxes(tickformat=".0%")
    return style_fig(fig)



@cache.memoize()
def prepare_model_data() -> pd.DataFrame:
    df = load_data()
    model_df = df.copy().sort_values("FL_DATE")

    model_df["DAY_OF_WEEK"] = model_df["FL_DATE"].dt.dayofweek
    model_df["CARRIER_OTP_30D"] = (
        model_df.groupby(["AIRLINE_CODE", "ORIGIN", "DEST"])["ARR_DEL15"]
        .transform(lambda x: 1 - x.rolling(30, min_periods=1).mean())
    )

    cols = [
        "FL_DATE",
        "YEAR",
        "DEP_HOUR",
        "DAY_OF_WEEK",
        "MONTH",
        "ORIGIN",
        "DEST",
        "AIRLINE_CODE",
        "DISTANCE",
        "DEP_DELAY",
        "TAXI_OUT",
        "CARRIER_OTP_30D",
        "ARR_DEL15",
        "DELAY_DUE_CARRIER",
        "DELAY_DUE_WEATHER",
        "DELAY_DUE_NAS",
        "DELAY_DUE_LATE_AIRCRAFT",
    ]

    out = model_df[cols].copy()
    for c in ["DELAY_DUE_CARRIER", "DELAY_DUE_WEATHER", "DELAY_DUE_NAS", "DELAY_DUE_LATE_AIRCRAFT"]:
        out[c] = out[c].fillna(0)

    out = out.dropna()

    if len(out) > 250000:
        out = out.sample(250000, random_state=42).sort_values("FL_DATE")

    return out



@cache.memoize()
def fit_predictive_models() -> Tuple[go.Figure, go.Figure, go.Figure, html.Div]:
    df = load_data()
    model_df = prepare_model_data()

    feature_cols = [
        "DEP_HOUR",
        "DAY_OF_WEEK",
        "MONTH",
        "ORIGIN",
        "DEST",
        "AIRLINE_CODE",
        "DISTANCE",
        "DEP_DELAY",
        "TAXI_OUT",
        "CARRIER_OTP_30D",
    ]

    X = model_df[feature_cols].copy()
    y = model_df["ARR_DEL15"].copy()

    for col in ["ORIGIN", "DEST", "AIRLINE_CODE"]:
        X[col], _ = pd.factorize(X[col].astype(str))

    train_mask = model_df["YEAR"] < 2022
    if train_mask.sum() == 0 or (~train_mask).sum() == 0:
        split_idx = int(len(model_df) * 0.7)
        train_mask = pd.Series([True] * split_idx + [False] * (len(model_df) - split_idx), index=model_df.index)

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[~train_mask], y[~train_mask]

    models: Dict[str, object] = {
        "Logistic Regression": LogisticRegression(max_iter=300, random_state=42),
    }

    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(
            n_estimators=120,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            eval_metric="logloss",
            verbosity=0,
        )

    preds = {}
    scores = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        preds[name] = proba
        scores[name] = {
            "auc": roc_auc_score(y_test, proba),
            "f1": f1_score(y_test, pred),
            "acc": (pred == y_test).mean(),
        }

    roc_fig = go.Figure()
    for name, proba in preds.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC={scores[name]['auc']:.3f})"))
    roc_fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="gray"))
    )
    roc_fig.update_layout(
        title="ROC Curves - Model Comparison",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
    )
    roc_fig = style_fig(roc_fig, height=460)

    best_name = max(scores, key=lambda k: scores[k]["auc"])
    best_model = models[best_name]

    top_carriers = model_df["AIRLINE_CODE"].value_counts().head(10).index.tolist()
    prob_rows = []

    for hour in range(24):
        for carrier in top_carriers:
            src = model_df[model_df["AIRLINE_CODE"] == carrier].head(120)
            if len(src) == 0:
                continue
            synthetic = src[feature_cols].copy()
            synthetic["DEP_HOUR"] = hour
            for col in ["ORIGIN", "DEST", "AIRLINE_CODE"]:
                synthetic[col], _ = pd.factorize(synthetic[col].astype(str))
            prob = best_model.predict_proba(synthetic)[:, 1].mean()
            name_series = df[df["AIRLINE_CODE"] == carrier]["AIRLINE"]
            carrier_name = name_series.iloc[0] if len(name_series) else carrier
            prob_rows.append({"Hour": hour, "Carrier": carrier_name, "Probability": prob})

    prob_df = pd.DataFrame(prob_rows)
    prob_fig = px.line(
        prob_df,
        x="Hour",
        y="Probability",
        color="Carrier",
        title=f"Delay Probability by Scheduled Departure Hour ({best_name})",
        labels={"Hour": "Departure Hour", "Probability": "P(ARR_DEL15=1)"},
        markers=True,
    )
    prob_fig.update_layout(hovermode="x unified")
    prob_fig = style_fig(prob_fig, height=480)

    sw = model_df[model_df["AIRLINE_CODE"] == "WN"].copy()
    fi_cols = [
        "DEP_HOUR",
        "DAY_OF_WEEK",
        "MONTH",
        "ORIGIN",
        "DEST",
        "DISTANCE",
        "DEP_DELAY",
        "TAXI_OUT",
        "CARRIER_OTP_30D",
        "DELAY_DUE_CARRIER",
        "DELAY_DUE_WEATHER",
        "DELAY_DUE_NAS",
        "DELAY_DUE_LATE_AIRCRAFT",
    ]

    fi_rows: List[dict] = []
    for year in [2019, 2022, 2023]:
        yr = sw[sw["YEAR"] == year].copy()
        if len(yr) < 400:
            continue
        Xy = yr[fi_cols].copy()
        yy = yr["ARR_DEL15"].copy()
        for c in ["ORIGIN", "DEST"]:
            Xy[c], _ = pd.factorize(Xy[c].astype(str))

        if HAS_XGBOOST:
            m = XGBClassifier(
                n_estimators=70,
                max_depth=6,
                learning_rate=0.08,
                random_state=42,
                eval_metric="logloss",
                verbosity=0,
            )
        else:
            m = LogisticRegression(max_iter=300, random_state=42)

        if len(yr) > 30000:
            yr = yr.sample(30000, random_state=42)
            Xy = yr[fi_cols].copy()
            yy = yr["ARR_DEL15"].copy()
            for c in ["ORIGIN", "DEST"]:
                Xy[c], _ = pd.factorize(Xy[c].astype(str))

        m.fit(Xy, yy)
        if HAS_XGBOOST:
            importances = m.feature_importances_
        else:
            importances = np.abs(m.coef_[0])
        for col, val in zip(fi_cols, importances):
            fi_rows.append({"Year": str(year), "Feature": col, "Importance": float(val)})

    fi_df = pd.DataFrame(fi_rows)
    fi_fig = px.bar(
        fi_df.sort_values("Importance", ascending=False),
        x="Importance",
        y="Feature",
        color="Year",
        facet_col="Year",
        orientation="h",
        title="Southwest Feature Importance Evolution",
        labels={"Importance": "Model Importance", "Feature": "Feature"},
    )
    fi_fig.update_layout(showlegend=False)
    fi_fig = style_fig(fi_fig, height=540)

    metrics = html.Div(
        [
            html.Div(f"Best model: {best_name}", className="insight-chip"),
            html.Div(f"AUC: {scores[best_name]['auc']:.3f}", className="insight-chip"),
            html.Div(f"F1: {scores[best_name]['f1']:.3f}", className="insight-chip"),
            html.Div(f"Accuracy: {scores[best_name]['acc']:.3f}", className="insight-chip"),
        ],
        className="chip-row",
    )

    return roc_fig, prob_fig, fi_fig, metrics



@cache.memoize()
def fig_southwest_baseline() -> go.Figure:
    df = load_data()
    wn = df[df["AIRLINE_CODE"] == "WN"]
    wn_m = wn[wn["YEAR"] == 2019].groupby(wn[wn["YEAR"] == 2019]["FL_DATE"].dt.to_period("M")).agg(
        OTP=("ARR_DEL15", lambda x: 1 - x.mean())
    )
    wn_m = wn_m.reset_index()
    wn_m["PERIOD"] = pd.to_datetime(wn_m["FL_DATE"].astype(str))
    wn_m["GROUP"] = "Southwest"

    ind = df[df["YEAR"] == 2019].groupby(df[df["YEAR"] == 2019]["FL_DATE"].dt.to_period("M")).agg(
        OTP=("ARR_DEL15", lambda x: 1 - x.mean())
    )
    ind = ind.reset_index()
    ind["PERIOD"] = pd.to_datetime(ind["FL_DATE"].astype(str))
    ind["GROUP"] = "Industry Avg"

    combo = pd.concat([wn_m[["PERIOD", "OTP", "GROUP"]], ind[["PERIOD", "OTP", "GROUP"]]], ignore_index=True)

    fig = px.line(
        combo,
        x="PERIOD",
        y="OTP",
        color="GROUP",
        markers=True,
        title="2019 Baseline: Monthly OTP (Southwest vs Industry)",
        labels={"PERIOD": "Month", "OTP": "OTP Rate", "GROUP": "Group"},
    )
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(hovermode="x unified")
    return style_fig(fig)



@cache.memoize()
def fig_southwest_delay_pies() -> go.Figure:
    df = load_data()
    wn = df[df["AIRLINE_CODE"] == "WN"]
    wn_causes = wn[wn["YEAR"] == 2019][list(CAUSE_COLS.keys())].sum()
    ind_causes = df[df["YEAR"] == 2019][list(CAUSE_COLS.keys())].sum()

    wn_pct = wn_causes / wn_causes.sum()
    ind_pct = ind_causes / ind_causes.sum()

    labels = [CAUSE_COLS[c] for c in CAUSE_COLS]

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "pie"}, {"type": "pie"}]],
        subplot_titles=("Southwest 2019", "Industry 2019"),
    )
    fig.add_trace(go.Pie(labels=labels, values=wn_pct.values, name="Southwest"), row=1, col=1)
    fig.add_trace(go.Pie(labels=labels, values=ind_pct.values, name="Industry"), row=1, col=2)
    fig.update_layout(title_text="2019 Delay Cause Attribution")
    return style_fig(fig, height=500)



@cache.memoize()
def fig_southwest_capacity() -> go.Figure:
    df = load_data()
    wn = df[df["AIRLINE_CODE"] == "WN"]
    wn_capacity = wn.groupby("YEAR", as_index=False).size().rename(columns={"size": "FLIGHTS"})
    ind_capacity = df.groupby("YEAR", as_index=False).size().rename(columns={"size": "FLIGHTS"})

    wn_base = wn_capacity.loc[wn_capacity["YEAR"] == 2019, "FLIGHTS"]
    ind_base = ind_capacity.loc[ind_capacity["YEAR"] == 2019, "FLIGHTS"]

    if len(wn_base):
        wn_capacity["RECOVERY_INDEX"] = 100 * wn_capacity["FLIGHTS"] / wn_base.iloc[0]
    else:
        wn_capacity["RECOVERY_INDEX"] = np.nan

    if len(ind_base):
        ind_capacity["RECOVERY_INDEX"] = 100 * ind_capacity["FLIGHTS"] / ind_base.iloc[0]
    else:
        ind_capacity["RECOVERY_INDEX"] = np.nan

    wn_capacity["GROUP"] = "Southwest"
    ind_capacity["GROUP"] = "Industry"

    combo = pd.concat([wn_capacity, ind_capacity], ignore_index=True)

    fig = px.line(
        combo,
        x="YEAR",
        y="RECOVERY_INDEX",
        color="GROUP",
        markers=True,
        title="Capacity Recovery Index (2019 = 100)",
        labels={"YEAR": "Year", "RECOVERY_INDEX": "Recovery Index", "GROUP": "Group"},
    )
    fig.add_hline(y=100, line_dash="dot")
    fig.add_vrect(x0=2019.5, x1=2020.3, fillcolor="red", opacity=0.1, line_width=0)
    fig.update_layout(hovermode="x unified")
    return style_fig(fig)



@cache.memoize()
def fig_southwest_carrier_delay() -> go.Figure:
    df = load_data()
    wn = df[df["AIRLINE_CODE"] == "WN"]
    src = wn.groupby(pd.to_datetime(wn["FL_DATE"]).dt.to_period("M")).agg(
        CARRIER_DELAY_MIN=("DELAY_DUE_CARRIER", "sum"),
        FLIGHTS=("DELAY_DUE_CARRIER", "count"),
    )
    src = src.reset_index()
    src["DATE"] = pd.to_datetime(src["FL_DATE"].astype(str))
    src["CARRIER_DELAY_PER_FLIGHT"] = src["CARRIER_DELAY_MIN"] / src["FLIGHTS"]

    fig = px.line(
        src,
        x="DATE",
        y="CARRIER_DELAY_PER_FLIGHT",
        title="Southwest Carrier Delay per Flight (Monthly)",
        labels={"DATE": "Date", "CARRIER_DELAY_PER_FLIGHT": "Carrier Delay (min/flight)"},
    )
    fig.add_vrect(x0="2022-06-01", x1="2022-12-31", fillcolor="orange", opacity=0.15, line_width=0)
    fig.add_vrect(x0="2020-03-01", x1="2020-06-30", fillcolor="red", opacity=0.1, line_width=0)
    return style_fig(fig)



@cache.memoize()
def fig_southwest_dec_cancel() -> go.Figure:
    df = load_data()
    dec = df[(df["FL_DATE"] >= "2022-12-01") & (df["FL_DATE"] <= "2022-12-31")].copy()
    daily = dec.groupby(["FL_DATE", "AIRLINE_CODE"], as_index=False).agg(
        FLIGHTS=("FL_DATE", "count"), CANCELLED=("CANCELLED", "sum")
    )
    daily["CANCEL_RATE"] = daily["CANCELLED"] / daily["FLIGHTS"]

    wn = daily[daily["AIRLINE_CODE"] == "WN"]
    other = daily[daily["AIRLINE_CODE"] != "WN"].groupby("FL_DATE", as_index=False)["CANCEL_RATE"].mean()
    other["AIRLINE_CODE"] = "Other Carriers (Avg)"

    combo = pd.concat([wn[["FL_DATE", "CANCEL_RATE", "AIRLINE_CODE"]], other], ignore_index=True)
    fig = px.line(
        combo,
        x="FL_DATE",
        y="CANCEL_RATE",
        color="AIRLINE_CODE",
        markers=True,
        title="December 2022 Daily Cancellation Rates: Southwest vs Industry",
        labels={"FL_DATE": "Date", "CANCEL_RATE": "Cancellation Rate", "AIRLINE_CODE": "Carrier"},
    )
    fig.add_vrect(x0="2022-12-21", x1="2022-12-22", fillcolor="lightblue", opacity=0.3, line_width=0)
    fig.add_vrect(x0="2022-12-23", x1="2022-12-29", fillcolor="red", opacity=0.2, line_width=0)
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(hovermode="x unified")
    return style_fig(fig)



@cache.memoize()
def fig_southwest_cancel_phase() -> go.Figure:
    df = load_data()
    cancel_map = {"A": "Carrier", "B": "Weather", "C": "NAS", "D": "Security"}
    phases = {
        "Dec 21-22 (Storm)": ("2022-12-21", "2022-12-22"),
        "Dec 23-25 (Christmas)": ("2022-12-23", "2022-12-25"),
        "Dec 26-29 (Post-Storm)": ("2022-12-26", "2022-12-29"),
    }

    rows = []
    for name, (start, end) in phases.items():
        s = df[(df["FL_DATE"] >= start) & (df["FL_DATE"] <= end) & (df["AIRLINE_CODE"] == "WN")]
        counts = s["CANCELLATION_CODE"].value_counts()
        for code, value in counts.items():
            rows.append({"Phase": name, "Code": cancel_map.get(code, "Unknown"), "Count": int(value)})

    phase_df = pd.DataFrame(rows)
    fig = px.bar(
        phase_df,
        x="Phase",
        y="Count",
        color="Code",
        barmode="group",
        title="Southwest Cancellation Codes by Phase (Dec 2022)",
        labels={"Count": "Cancellations", "Code": "Code"},
    )
    return style_fig(fig)



@cache.memoize()
def fig_southwest_airport_cancel() -> go.Figure:
    df = load_data()
    melt = df[(df["FL_DATE"] >= "2022-12-22") & (df["FL_DATE"] <= "2022-12-29") & (df["AIRLINE_CODE"] == "WN")].copy()
    airport = melt.groupby("ORIGIN", as_index=False).agg(FLIGHTS=("FL_DATE", "count"), CANCELLED=("CANCELLED", "sum"))
    airport["CANCEL_RATE"] = airport["CANCELLED"] / airport["FLIGHTS"]
    airport = airport.sort_values("CANCEL_RATE", ascending=False).head(15)

    fig = px.bar(
        airport,
        x="ORIGIN",
        y="CANCEL_RATE",
        color="CANCEL_RATE",
        color_continuous_scale="Reds",
        title="Top 15 Southwest Origins by Cancellation Rate (Dec 22-29, 2022)",
        labels={"ORIGIN": "Airport", "CANCEL_RATE": "Cancellation Rate"},
    )
    fig.update_yaxes(tickformat=".0%")
    return style_fig(fig)



@cache.memoize()
def fig_southwest_recovery_2023() -> go.Figure:
    df = load_data()
    wn = df[df["AIRLINE_CODE"] == "WN"]
    wn_m = wn[wn["YEAR"] == 2023].groupby(wn[wn["YEAR"] == 2023]["FL_DATE"].dt.to_period("M")).agg(
        OTP=("ARR_DEL15", lambda x: 1 - x.mean())
    )
    wn_m = wn_m.reset_index()
    wn_m["DATE"] = pd.to_datetime(wn_m["FL_DATE"].astype(str))
    wn_m["GROUP"] = "Southwest"

    ind_m = df[df["YEAR"] == 2023].groupby(df[df["YEAR"] == 2023]["FL_DATE"].dt.to_period("M")).agg(
        OTP=("ARR_DEL15", lambda x: 1 - x.mean())
    )
    ind_m = ind_m.reset_index()
    ind_m["DATE"] = pd.to_datetime(ind_m["FL_DATE"].astype(str))
    ind_m["GROUP"] = "Industry Avg"

    combo = pd.concat([wn_m[["DATE", "OTP", "GROUP"]], ind_m[["DATE", "OTP", "GROUP"]]], ignore_index=True)
    fig = px.line(
        combo,
        x="DATE",
        y="OTP",
        color="GROUP",
        markers=True,
        title="2023 Recovery: Monthly On-Time Performance",
        labels={"DATE": "Month", "OTP": "OTP Rate", "GROUP": "Group"},
    )
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(hovermode="x unified")
    return style_fig(fig)



@cache.memoize()
def fig_southwest_cause_shift() -> go.Figure:
    df = load_data()
    wn = df[df["AIRLINE_CODE"] == "WN"]
    d2019 = wn[wn["YEAR"] == 2019][list(CAUSE_COLS.keys())].sum()
    d2022 = wn[(wn["YEAR"] == 2022) & (wn["FL_DATE"] < "2022-12-22")][list(CAUSE_COLS.keys())].sum()
    d2023 = wn[wn["YEAR"] == 2023][list(CAUSE_COLS.keys())].sum()

    data = {
        "2019": d2019 / d2019.sum(),
        "2022 (Pre-Melt)": d2022 / d2022.sum(),
        "2023 (Post-Recovery)": d2023 / d2023.sum(),
    }

    labels = [CAUSE_COLS[c] for c in CAUSE_COLS]
    fig = make_subplots(
        rows=1,
        cols=3,
        specs=[[{"type": "pie"}, {"type": "pie"}, {"type": "pie"}]],
        subplot_titles=tuple(data.keys()),
    )

    for i, (_, vals) in enumerate(data.items(), start=1):
        fig.add_trace(go.Pie(labels=labels, values=vals.values), row=1, col=i)

    fig.update_layout(title_text="Southwest Delay Cause Composition Over Time")
    return style_fig(fig, height=460)



def insight_list(items: List[str]) -> html.Ul:
    return html.Ul([html.Li(i) for i in items], className="insight-list")



def build_dashboard() -> Dash:
    app = Dash(__name__)
    app.title = "Flight Reliability Case Study Dashboard"
    cache.init_app(app.server)

    df = load_data()
    overview_daily = fig_daily_volume()

    industry_figs = {
        "recovery": fig_recovery_top5(),
        "cause_year": fig_delay_cause_year(),
        "diurnal": fig_diurnal(),
        "seasonality": fig_seasonality(),
        "rolling": fig_rolling_otp(),
        "severity": fig_delay_severity(),
        "cancel_month": fig_cancel_month(),
    }

    comparative_figs = {
        "bubble2019": fig_bubble(2019),
        "bubble2022": fig_bubble(2022),
        "rank": fig_rank_slope(),
        "violin": fig_violin_delay(),
        "cause": fig_delay_cause_carrier(),
        "top10": fig_monthly_top10(),
        "intensity": fig_intensity_scatter(),
        "airport_heat": fig_airport_heatmap(),
    }

    geo_figs = {
        "hub_delay": fig_hub_delay(),
        "hub_sankey": fig_hub_sankey(),
        "worst_routes": fig_worst_routes(),
    }

    pred_roc, pred_prob, pred_fi, pred_metrics = fit_predictive_models()

    sw_figs = {
        "baseline": fig_southwest_baseline(),
        "delay_pies": fig_southwest_delay_pies(),
        "capacity": fig_southwest_capacity(),
        "carrier_delay": fig_southwest_carrier_delay(),
        "dec_cancel": fig_southwest_dec_cancel(),
        "phase": fig_southwest_cancel_phase(),
        "airport": fig_southwest_airport_cancel(),
        "recovery": fig_southwest_recovery_2023(),
        "shift": fig_southwest_cause_shift(),
    }

    app.layout = html.Div(
        [
            html.Div(
                [
                    html.H1("U.S. Flight Reliability and Southwest Meltdown Case Study"),
                    html.P(
                        "End-to-end analytics dashboard spanning industry trends, cross-carrier benchmarking, network structure, predictive modeling, and Southwest operational failure-recovery narrative."
                    ),
                ],
                className="hero",
            ),
            kpi_cards(df),
            dcc.Tabs(
                [
                    dcc.Tab(
                        label="Overview",
                        children=[
                            dcc.Graph(figure=overview_daily),
                            insight_list(
                                [
                                    "COVID shock caused system-wide demand collapse in 2020.",
                                    "Recovery was uneven, with disruption spikes in late 2022.",
                                    "2023 improved versus 2022 but remained below stable pre-pandemic reliability.",
                                ]
                            ),
                        ],
                    ),
                    dcc.Tab(
                        label="Industry Analytics",
                        children=[
                            dcc.Graph(figure=industry_figs["recovery"]),
                            dcc.Graph(figure=industry_figs["cause_year"]),
                            dcc.Graph(figure=industry_figs["diurnal"]),
                            dcc.Graph(figure=industry_figs["seasonality"]),
                            dcc.Graph(figure=industry_figs["rolling"]),
                            dcc.Graph(figure=industry_figs["severity"]),
                            dcc.Graph(figure=industry_figs["cancel_month"]),
                            insight_list(
                                [
                                    "Late aircraft and carrier delays dominate total controllable delay burden.",
                                    "Evening windows accumulate propagated delay from earlier operations.",
                                    "June and December are structurally high-risk delay periods.",
                                ]
                            ),
                        ],
                    ),
                    dcc.Tab(
                        label="Comparative Benchmarking",
                        children=[
                            dcc.Graph(figure=comparative_figs["bubble2019"]),
                            dcc.Graph(figure=comparative_figs["bubble2022"]),
                            dcc.Graph(figure=comparative_figs["rank"]),
                            dcc.Graph(figure=comparative_figs["violin"]),
                            dcc.Graph(figure=comparative_figs["cause"]),
                            dcc.Graph(figure=comparative_figs["top10"]),
                            dcc.Graph(figure=comparative_figs["intensity"]),
                            dcc.Graph(figure=comparative_figs["airport_heat"]),
                            insight_list(
                                [
                                    "Carrier positions shift materially under disruption stress conditions.",
                                    "High volume alone does not guarantee better reliability outcomes.",
                                    "Taxi-out and delay distribution expose congestion and operational fragility.",
                                ]
                            ),
                        ],
                    ),
                    dcc.Tab(
                        label="Geospatial Network",
                        children=[
                            dcc.Graph(figure=geo_figs["hub_delay"]),
                            dcc.Graph(figure=geo_figs["hub_sankey"]),
                            dcc.Graph(figure=geo_figs["worst_routes"]),
                            insight_list(
                                [
                                    "Some high-volume hubs systematically generate more outbound delay.",
                                    "Delay risk transfers along dense hub-to-hub corridors.",
                                    "Worst routes often combine high cancellation probability with controllable causes.",
                                ]
                            ),
                        ],
                    ),
                    dcc.Tab(
                        label="Predictive Analytics",
                        children=[
                            pred_metrics,
                            dcc.Graph(figure=pred_roc),
                            dcc.Graph(figure=pred_prob),
                            dcc.Graph(figure=pred_fi),
                            insight_list(
                                [
                                    "Departure timing and network context explain substantial delay risk variation.",
                                    "Model discrimination is strong enough for operational risk stratification.",
                                    "Southwest feature-importance shifts indicate changing failure drivers over years.",
                                ]
                            ),
                        ],
                    ),
                    dcc.Tab(
                        label="Southwest Deep Dive",
                        children=[
                            dcc.Graph(figure=sw_figs["baseline"]),
                            dcc.Graph(figure=sw_figs["delay_pies"]),
                            dcc.Graph(figure=sw_figs["capacity"]),
                            dcc.Graph(figure=sw_figs["carrier_delay"]),
                            dcc.Graph(figure=sw_figs["dec_cancel"]),
                            dcc.Graph(figure=sw_figs["phase"]),
                            dcc.Graph(figure=sw_figs["airport"]),
                            dcc.Graph(figure=sw_figs["recovery"]),
                            dcc.Graph(figure=sw_figs["shift"]),
                            insight_list(
                                [
                                    "2019 baseline was competitive but structurally exposed to cascading late-aircraft effects.",
                                    "2021-2022 growth outpaced operational infrastructure and crew resilience.",
                                    "Dec 2022 divergence proves operational collapse beyond weather shock.",
                                    "2023 improvement signals recovery, not full return to pre-risk posture.",
                                ]
                            ),
                        ],
                    ),
                ]
            ),
            html.Div(
                "Built for Plotly Dash integration with concise analytics-ready narratives.",
                className="footer",
            ),
        ],
        className="container",
    )

    app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            body { margin: 0; font-family: 'Segoe UI', 'Helvetica Neue', sans-serif; background: #f6f8fb; color: #0f172a; }
            .container { max-width: 1400px; margin: 0 auto; padding: 18px 24px 36px; }
            .hero { background: linear-gradient(135deg, #0b3c5d, #1f7a8c); color: white; border-radius: 14px; padding: 18px 20px; margin-bottom: 16px; }
            .hero h1 { margin: 0 0 6px; font-size: 30px; }
            .hero p { margin: 0; font-size: 15px; opacity: 0.95; }
            .kpi-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; margin-bottom: 12px; }
            .kpi-card { background: white; border-radius: 10px; padding: 12px; border: 1px solid #e2e8f0; }
            .kpi-title { font-size: 12px; color: #475569; margin-bottom: 8px; }
            .kpi-value { font-size: 24px; font-weight: 650; color: #0f172a; }
            .insight-list { background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 28px; margin: 8px 0 18px; }
            .insight-list li { margin-bottom: 6px; }
            .chip-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0; }
            .insight-chip { background: #ecfeff; color: #155e75; border: 1px solid #a5f3fc; border-radius: 999px; padding: 6px 12px; font-size: 13px; }
            .footer { margin-top: 14px; color: #475569; font-size: 13px; text-align: center; }
            @media (max-width: 1100px) {
                .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""

    return app


if __name__ == "__main__":
    APP = build_dashboard()
    APP.run(debug=True, host="127.0.0.1", port=8050)
