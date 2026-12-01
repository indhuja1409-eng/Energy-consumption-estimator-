import io
import zipfile

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

st.set_page_config(page_title="Smart Household Energy Estimator", layout="centered")

# =====================================================================
# Defaults (typical Indian urban home, roughly 300-400 kWh/month)
# =====================================================================
DEFAULTS = pd.DataFrame(
    [
        # Appliance, Category, Watts, Qty, Hours/day, Months/yr, Standby W
        ["Split AC (1.5 ton)", "Heating & Cooling", 1500, 1, 5.0, 5, 0],
        ["Ceiling fan", "Heating & Cooling", 75, 4, 8.0, 10, 0],
        ["Refrigerator", "Kitchen", 150, 1, 8.0, 12, 0],
        ["Induction cooktop", "Kitchen", 1500, 1, 1.0, 12, 1],
        ["Mixer / grinder", "Kitchen", 500, 1, 0.3, 12, 0],
        ["Microwave", "Kitchen", 1200, 1, 0.2, 12, 2],
        ["Washing machine", "Laundry", 500, 1, 0.6, 12, 1],
        ["Water heater (geyser)", "Water", 2000, 1, 0.5, 8, 0],
        ["Water pump", "Water", 750, 1, 0.5, 12, 0],
        ["LED bulbs", "Lighting", 9, 10, 5.0, 12, 0],
        ["Incandescent bulbs", "Lighting", 60, 2, 3.0, 12, 0],
        ["TV", "Electronics", 100, 1, 4.0, 12, 8],
        ["Laptop / desktop", "Electronics", 100, 2, 6.0, 12, 4],
        ["Router / Wi-Fi", "Electronics", 12, 1, 24.0, 12, 0],
    ],
    columns=["Appliance", "Category", "Watts", "Qty", "Hours/day", "Months/yr", "Standby W"],
)

# Sample slab structure used in the project report (illustrative only)
DEFAULT_SLABS = pd.DataFrame(
    {"Up to (units/month)": [100, 300, 500, 99999], "Rate per unit": [5.50, 7.50, 10.00, 12.00]}
)

DAYS_PER_MONTH = 30.4
UCI_URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"


# =====================================================================
# Helper functions
# =====================================================================
def annual_kwh(df: pd.DataFrame) -> pd.Series:
    """Active use for the months it runs + standby draw for the remaining hours all year."""
    active = df["Watts"] * df["Hours/day"] / 1000 * DAYS_PER_MONTH * df["Months/yr"]
    idle_hours = (24 - df["Hours/day"]).clip(lower=0)
    standby = df["Standby W"] * idle_hours / 1000 * DAYS_PER_MONTH * 12
    return (active + standby) * df["Qty"]


def slab_bill(units: float, slabs: pd.DataFrame) -> float:
    """Energy charge for one month, applying each slab rate only to the units inside that slab."""
    total, prev = 0.0, 0.0
    for limit, rate_ in slabs.sort_values("Up to (units/month)").itertuples(index=False):
        take = min(units, limit) - prev
        if take > 0:
            total += take * rate_
        prev = limit
    return total


def build_features(daily: pd.Series) -> pd.DataFrame:
    """Turn the daily kWh series into a table the models can learn from."""
    data = pd.DataFrame({"consumption": daily})
    data["lag_1"] = data["consumption"].shift(1)   # yesterday's consumption
    data["lag_7"] = data["consumption"].shift(7)   # same day last week
    data["dayofweek"] = data.index.dayofweek       # 0 = Monday ... 6 = Sunday
    data["month"] = data.index.month
    data["is_weekend"] = (data.index.dayofweek >= 5).astype(int)
    data["avg_7"] = data["consumption"].shift(1).rolling(7).mean()  # average of the last 7 days
    return data.dropna()


FEATURES = ["lag_1", "lag_7", "avg_7", "dayofweek", "month", "is_weekend"]


def parse_uci(file_like) -> pd.Series:
    """UCI file -> daily consumption in kWh/day (mean kW x 24; robust to missing minutes)."""
    raw = pd.read_csv(
        file_like, sep=";", na_values=["?"], low_memory=False,
        usecols=["Date", "Time", "Global_active_power"],
    )
    raw["datetime"] = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S")
    kw = raw.set_index("datetime")["Global_active_power"].astype(float)
    daily = kw.resample("D").mean() * 24
    return daily.dropna()


def run_models(daily: pd.Series, split_date: str):
    data = build_features(daily)
    # Time-based split: train on the past, test on the future
    train = data.loc[:split_date]
    test = data.loc[pd.Timestamp(split_date) + pd.Timedelta(days=1):]
    X_tr, y_tr = train[FEATURES], train["consumption"]
    X_te, y_te = test[FEATURES], test["consumption"]

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    }
    preds = {"Baseline (7-day average)": test["avg_7"].values}
    importances = None
    for name, mdl in models.items():
        mdl.fit(X_tr, y_tr)
        preds[name] = mdl.predict(X_te)
        if name == "Random Forest":
            importances = pd.Series(mdl.feature_importances_, index=FEATURES).sort_values()

    rows = []
    for name, p in preds.items():
        rows.append({
            "Model": name,
            "MAE (kWh)": mean_absolute_error(y_te, p),
            "RMSE (kWh)": float(np.sqrt(mean_squared_error(y_te, p))),
            "R2": r2_score(y_te, p),
        })
    metrics = pd.DataFrame(rows).round(3)
    pred_df = pd.DataFrame({"Actual": y_te.values, **preds}, index=y_te.index)
    return metrics, pred_df, importances, len(train), len(test)


@st.cache_data(show_spinner="Downloading UCI dataset (about 20 MB)...")
def load_uci_online() -> pd.Series:
    r = requests.get(UCI_URL, timeout=120)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    txt = [n for n in z.namelist() if n.endswith(".txt")][0]
    with z.open(txt) as f:
        return parse_uci(f)


@st.cache_data(show_spinner="Reading uploaded file...")
def load_uci_upload(data: bytes) -> pd.Series:
    return parse_uci(io.BytesIO(data))


# =====================================================================
# Sidebar: household & tariff
# =====================================================================
with st.sidebar:
    st.header("Household")
    occupants = st.number_input("Occupants", 1, 12, 3)
    area = st.number_input("Home size (m²)", 20, 600, 110, step=5)

    st.header("Tariff")
    currency = st.text_input("Currency symbol", "₹")
    tariff_type = st.radio("Tariff type", ["Slab tariff", "Flat rate"], horizontal=True)
    if tariff_type == "Flat rate":
        rate = st.number_input(f"Rate ({currency}/kWh)", 0.5, 50.0, 7.0, step=0.5)
        slabs = None
    else:
        st.caption("Edit the slabs to match your state electricity board.")
        slabs = st.data_editor(DEFAULT_SLABS, hide_index=True, use_container_width=True, key="slabs")
        slabs = slabs.dropna()
    fixed = st.number_input(f"Fixed monthly fee ({currency})", 0.0, 2000.0, 50.0, step=10.0)
    co2 = st.number_input("Grid CO₂ (kg/kWh)", 0.0, 1.5, 0.71, step=0.01)


def energy_charge(monthly_kwh: float) -> float:
    return slab_bill(monthly_kwh, slabs) if slabs is not None else monthly_kwh * rate


def monthly_bill(monthly_kwh: float, shifted: float = 0, disc: float = 0) -> float:
    return energy_charge(monthly_kwh) * (1 - shifted / 100 * disc / 100) + fixed


# =====================================================================
# Page
# =====================================================================
st.title("Smart Household Energy Estimator")
tab_est, tab_ai = st.tabs(["Estimator", "AI Forecast (UCI data)"])

# ---------------------------------------------------------------------
# TAB 1: Appliance-based estimator
# ---------------------------------------------------------------------
with tab_est:
    st.caption("Edit the table below – add, remove or tweak appliances. Results update live.")

    edited = st.data_editor(
        DEFAULTS,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "Watts": st.column_config.NumberColumn(min_value=0, step=10),
            "Qty": st.column_config.NumberColumn(min_value=0, step=1),
            "Hours/day": st.column_config.NumberColumn(min_value=0, max_value=24, step=0.25),
            "Months/yr": st.column_config.NumberColumn(min_value=0, max_value=12, step=1),
            "Standby W": st.column_config.NumberColumn(min_value=0, step=1),
            "Category": st.column_config.SelectboxColumn(
                options=sorted(DEFAULTS["Category"].unique().tolist() + ["Other"])
            ),
        },
        key="appliances",
    )

    df = edited.dropna(subset=["Appliance"]).fillna(0).copy()
    df["Category"] = df["Category"].replace(0, "Other")
    df["kWh/yr"] = annual_kwh(df)

    st.subheader("What-if upgrades")
    c1, c2 = st.columns(2)
    with c1:
        led = st.toggle("Replace incandescent with LED", False)
        standby_off = st.toggle("Smart plugs cut standby power", False)
    with c2:
        thermostat = st.slider("Smart thermostat savings on heating/cooling", 0, 30, 0, format="%d%%")
        shift = st.slider("Share of use shifted to off-peak", 0, 50, 0, format="%d%%")
        offpeak_disc = st.slider("Off-peak discount", 0, 50, 30, format="%d%%") if shift else 0

    scn = df.copy()
    if led:
        m = scn["Appliance"].str.contains("incandescent", case=False)
        scn.loc[m, "Watts"] = scn.loc[m, "Watts"] * 0.15
    if standby_off:
        scn["Standby W"] = 0
    scn["kWh/yr"] = annual_kwh(scn)
    hvac = scn["Category"] == "Heating & Cooling"
    scn.loc[hvac, "kWh/yr"] *= 1 - thermostat / 100

    base_kwh, scn_kwh = df["kWh/yr"].sum(), scn["kWh/yr"].sum()
    base_bill_m = monthly_bill(base_kwh / 12)
    scn_bill_m = monthly_bill(scn_kwh / 12, shift, offpeak_disc)
    base_cost, scn_cost = base_bill_m * 12, scn_bill_m * 12

    st.subheader("Your estimate")
    m1, m2 = st.columns(2)
    m1.metric("Monthly usage", f"{scn_kwh / 12:,.0f} kWh",
              f"{(scn_kwh - base_kwh) / 12:,.0f} kWh" if scn_kwh != base_kwh else None, delta_color="inverse")
    m2.metric("Monthly bill", f"{currency}{scn_bill_m:,.2f}",
              f"{currency}{scn_bill_m - base_bill_m:,.2f}" if scn_bill_m != base_bill_m else None, delta_color="inverse")
    m3, m4 = st.columns(2)
    m3.metric("Yearly cost", f"{currency}{scn_cost:,.0f}")
    m4.metric("Yearly CO₂", f"{scn_kwh * co2 / 1000:,.2f} t")

    if scn_cost < base_cost:
        st.success(f"Upgrades save about **{currency}{base_cost - scn_cost:,.0f}/year** "
                   f"and **{(base_kwh - scn_kwh) * co2:,.0f} kg CO₂**.")

    st.caption(f"≈ {scn_kwh / occupants:,.0f} kWh/person/yr · {scn_kwh / area:,.0f} kWh/m²/yr")

    t1, t2 = st.tabs(["By category", "Top appliances"])
    with t1:
        st.bar_chart(scn.groupby("Category")["kWh/yr"].sum().sort_values(), horizontal=True)
    with t2:
        top = scn.groupby("Appliance")["kWh/yr"].sum().sort_values(ascending=False).head(8)
        st.bar_chart(top, horizontal=True)

    st.subheader("Personalised tips")
    tips = []
    sb = (df["Standby W"] * (24 - df["Hours/day"]).clip(lower=0) / 1000 * DAYS_PER_MONTH * 12 * df["Qty"]).sum()
    if sb / max(base_kwh, 1) > 0.05:
        tips.append(f"Standby draw wastes ~{sb:,.0f} kWh/yr. Try smart plugs.")
    inc = df[df["Appliance"].str.contains("incandescent", case=False)]["kWh/yr"].sum()
    if inc > 0:
        tips.append(f"Swapping incandescent bulbs to LED could save ~{inc * 0.85:,.0f} kWh/yr.")
    h = df[df["Category"] == "Heating & Cooling"]["kWh/yr"].sum()
    if h / max(base_kwh, 1) > 0.25:
        tips.append(f"Heating/cooling is {h / base_kwh:.0%} of your use – a smart thermostat could save 10–15%.")
    if slabs is not None:
        cur = scn_kwh / 12
        higher = slabs[slabs["Up to (units/month)"] > cur].sort_values("Up to (units/month)")
        lower_limit = slabs[slabs["Up to (units/month)"] <= cur]["Up to (units/month)"].max()
        if not higher.empty and pd.notna(lower_limit) and cur - lower_limit < 0.15 * max(lower_limit, 1):
            tips.append(f"You are only {cur - lower_limit:,.0f} kWh/month above the {lower_limit:,.0f}-unit "
                        f"slab limit. Cutting that much would move those units to a cheaper rate.")
        nxt = higher["Up to (units/month)"].iloc[0] if not higher.empty else None
        if nxt is not None and nxt < 99999 and nxt - cur < 0.1 * nxt:
            tips.append(f"Warning: only {nxt - cur:,.0f} kWh/month left before the next tariff slab ({nxt:,.0f} units).")
    if not df[df["Appliance"].str.contains("EV", case=False)].empty:
        tips.append("Schedule EV charging and laundry overnight if your tariff has off-peak rates.")
    for t in tips or ["Your usage looks well balanced."]:
        st.write("• " + t)

    st.download_button("Download breakdown (CSV)", scn.round(1).to_csv(index=False),
                       "energy_breakdown.csv", "text/csv")

# ---------------------------------------------------------------------
# TAB 2: Machine learning forecast on the UCI dataset
# ---------------------------------------------------------------------
with tab_ai:
    st.markdown(
        "Trains **Linear Regression, Decision Tree and Random Forest** on the "
        "UCI *Individual Household Electric Power Consumption* dataset to forecast **daily kWh**. "
        "Training uses data up to **31 Dec 2009**; testing uses **2010** (time-based split, no data leakage)."
    )
    uploaded = st.file_uploader("Optional: upload household_power_consumption.txt", type=["txt", "csv"])

    if st.button("Load data and train models", type="primary"):
        try:
            daily = load_uci_upload(uploaded.getvalue()) if uploaded else load_uci_online()
            with st.spinner("Training models..."):
                st.session_state["ai"] = (daily, *run_models(daily, "2009-12-31"))
        except Exception as e:
            st.error(f"Could not load the dataset automatically ({e}). "
                     "Download the zip from the UCI repository, extract it and upload the .txt file above.")

    if "ai" in st.session_state:
        daily, metrics, pred_df, importances, n_tr, n_te = st.session_state["ai"]
        st.success(f"Daily series: {len(daily):,} days  ·  train: {n_tr:,} days  ·  test: {n_te:,} days")

        st.subheader("Model comparison (test year 2010)")
        st.dataframe(metrics.set_index("Model"), use_container_width=True)
        best = metrics.iloc[1:].sort_values("RMSE (kWh)").iloc[0]
        base_rmse = metrics.iloc[0]["RMSE (kWh)"]
        gain = 1 - best["RMSE (kWh)"] / base_rmse
        if gain > 0:
            st.info(f"Best model: **{best['Model']}** with RMSE {best['RMSE (kWh)']:.2f} kWh "
                    f"({gain:.1%} lower than the 7-day-average baseline).")
        else:
            st.info(f"Best model: **{best['Model']}** with RMSE {best['RMSE (kWh)']:.2f} kWh. "
                    "It is not better than the simple 7-day-average baseline.")

        st.subheader("Actual vs predicted (daily kWh)")
        show = ["Actual", best["Model"]]
        last = st.slider("Days to show", 30, len(pred_df), min(120, len(pred_df)))
        st.line_chart(pred_df[show].tail(last))

        st.subheader("Which inputs matter most? (Random Forest)")
        st.bar_chart(importances, horizontal=True)

        st.subheader("From forecast to bill")
        monthly_pred = float(pred_df[best["Model"]].mean() * DAYS_PER_MONTH)
        monthly_act = float(pred_df["Actual"].mean() * DAYS_PER_MONTH)
        b1, b2 = st.columns(2)
        b1.metric("Predicted monthly usage", f"{monthly_pred:,.0f} kWh")
        b2.metric("Estimated monthly bill", f"{currency}{monthly_bill(monthly_pred):,.2f}")
        st.caption(f"Actual average in the test year: {monthly_act:,.0f} kWh/month. "
                   "Bill uses the tariff selected in the sidebar.")

        st.download_button("Download metrics (CSV)", metrics.to_csv(index=False),
                           "model_metrics.csv", "text/csv")

# Run with:  pip install streamlit pandas numpy scikit-learn requests && streamlit run energy_estimator.py
