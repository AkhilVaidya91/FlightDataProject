# U.S. Flight Reliability and Southwest Meltdown - Case Study Dashboard

An end-to-end analytics project built on five years of U.S. domestic flight data (2019-2023),
spanning industry-level trend analysis, cross-carrier benchmarking, network structure,
predictive delay modeling, and a deep-dive post-mortem on the Southwest Airlines
December 2022 operational meltdown and its 2023 recovery.

---

![Frontend screenshot](assets/image.png)

![Frontend screenshot](assets/2.png)
![Frontend screenshot](assets/3.png)
![Frontend screenshot](assets/4.png)

## Project Structure

```
project-root/
├── data/
│   └── flights_sample_3m.csv       # BTS flight records (~3M rows)
├── src/
│   └── dashboard.py                # Main dashboard module (all figures + Dash app)
└── README.md
```

---

## Data

**Source:** U.S. Bureau of Transportation Statistics (BTS) On-Time Performance dataset.

**Coverage:** 2019-2023 domestic flights, approximately 3 million sampled records.

**Key columns used:**

| Column | Description |
|---|---|
| `FL_DATE` | Flight date |
| `AIRLINE_CODE` | IATA carrier code |
| `ORIGIN` / `DEST` | Airport codes |
| `ARR_DELAY` / `DEP_DELAY` | Arrival and departure delay in minutes |
| `CANCELLED` | Binary cancellation flag |
| `DELAY_DUE_*` | Delay minutes attributed to carrier, weather, NAS, late aircraft, security |
| `TAXI_OUT` / `TAXI_IN` | Ground movement times |
| `CRS_DEP_TIME` | Scheduled departure time |
| `DISTANCE` | Route distance in miles |

**Derived features computed at load time:** `ARR_DEL15`, `DEP_DEL15`, `DEP_HOUR`, `ROUTE`, `DAY_NAME`.

---

## Dashboard Sections

### 1. Overview
- Daily domestic flight volume area chart with annotated event milestones:
  COVID-19 travel restrictions (March 2020), the December 2022 disruption,
  and Thanksgiving 2023.

### 2. Industry Analytics
- Carrier recovery index relative to 2019 baseline (top 5 by volume)
- Total delay minutes broken down by cause and year
- Diurnal delay pattern: average arrival delay by departure hour (2019 vs 2022)
- Seasonality heatmap: delay frequency by month and day of week
- Rolling 7-day OTP comparison across 2019, 2022, and 2023
- Positive arrival delay distribution (log-scale histogram)
- Monthly cancellation rates by year

### 3. Comparative Benchmarking
- Carrier bubble chart: OTP rate vs cancellation rate vs market share (2019 and 2022)
- Reliability ranking slope chart: OTP rank shifts between 2019 and 2023
- Violin plots of arrival delay distribution by carrier (top 10)
- Delay cause attribution per carrier (normalized stacked bars)
- Monthly flight volume small multiples for top 10 carriers
- Operational intensity scatter: average daily flights vs average taxi-out time
- Airport-hour taxi-out heatmap (top 10 origin airports)

### 4. Geospatial Network
- Hub delay generation index: mean departure delay for top 25 origin airports
- Hub-to-hub Sankey flow diagram (ATL, ORD, DFW, DEN, LAX) colored by delay transfer rate
- Top 10 worst routes by cancellation probability with dominant cause labeling

### 5. Predictive Analytics
- Three-model comparison: Logistic Regression, Random Forest, XGBoost
- ROC curves with AUC scores on a temporal hold-out (pre-2022 train, 2022+ test)
- Delay probability by departure hour per carrier (best model)
- Southwest feature importance evolution across 2019, 2022, and 2023

### 6. Southwest Deep Dive
- 2019 baseline OTP: Southwest vs industry monthly comparison
- 2019 delay cause composition: Southwest vs industry (pie charts)
- Capacity recovery index: Southwest vs industry (2019 = 100)
- Carrier-attributable delay per flight over the full timeline
- December 2022 daily cancellation rates: Southwest vs other carriers
- Cancellation code breakdown by storm phase (Dec 21-22, 23-25, 26-29)
- Top 15 Southwest origins by cancellation rate during the meltdown window
- 2023 monthly OTP recovery vs industry
- Delay cause composition shift: 2019, 2022 (pre-meltdown), 2023 (post-recovery)

---

## Setup and Installation

**Requirements:** Python 3.9+

Install dependencies:

```bash
pip install pandas numpy plotly dash scikit-learn xgboost
```

XGBoost is optional - the dashboard falls back to Random Forest if it is not installed.

Place the BTS data file at `data/flights_sample_3m.csv` relative to the project root.

Run the dashboard:

```bash
python src/dashboard.py
```

Open `http://127.0.0.1:8050` in your browser.

---

## Predictive Model Notes

The delay prediction target is `ARR_DEL15` (arrival delay >= 15 minutes on a non-cancelled flight).

Features used: departure hour, day of week, month, origin, destination, carrier, distance,
departure delay, taxi-out time, and a rolling 30-day carrier OTP estimate.

The temporal split uses pre-2022 data for training and 2022+ for evaluation to reflect
realistic deployment conditions. If the dataset does not span both sides of 2022, the
split falls back to a 70/30 ratio.

The feature importance section re-trains a separate model on Southwest-only data
for each of 2019, 2022, and 2023 to track how the underlying drivers of delay changed
across the disruption cycle.

---

## Key Findings

- COVID caused a near-total demand collapse in 2020; recovery was uneven across carriers
  and never fully restored pre-pandemic reliability levels by 2023.
- Evening departures accumulate significantly more propagated delay than morning slots
  due to compounding effects across the operating day.
- Southwest's 2019 baseline was competitive industry-wide but structurally exposed to
  cascading late-aircraft effects, which account for a disproportionate share of its delay mix.
- The December 2022 meltdown was not a weather event - post-storm cancellation codes
  shifted overwhelmingly to carrier-attributed causes, indicating systemic crew scheduling
  and recovery infrastructure failure.
- 2023 OTP improvement is real but the cause composition and feature importance profiles
  suggest Southwest had not fully returned to its pre-2022 operational risk posture by year-end.