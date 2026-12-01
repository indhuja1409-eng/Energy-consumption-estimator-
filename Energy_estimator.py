import pandas as pd
import streamlit as st

st.set_page_config(page_title="Home Energy Estimator", page_icon="⚡", layout="centered")

# ---------- Defaults ----------
DEFAULTS = pd.DataFrame(
    [
        # Appliance, Category, Watts, Qty, Hours/day, Months/yr, Standby W
        ["Central AC", "Heating & Cooling", 3000, 1, 6.0, 5, 0],
        ["Electric heater", "Heating & Cooling", 1500, 1, 4.0, 4, 0],
        ["Refrigerator", "Kitchen", 150, 1, 8.0, 12, 0],
        ["Oven / stove", "Kitchen", 2500, 1, 1.0, 12, 1],
        ["Dishwasher", "Kitchen", 1800, 1, 1.0, 12, 1],
        ["Washing machine", "Laundry", 500, 1, 0.8, 12, 1],
        ["Electric dryer", "Laundry", 3000, 1, 0.7, 12, 1],
        ["Water heater", "Water", 4000, 1, 2.5, 12, 0],
        ["LED bulbs", "Lighting", 9, 15, 5.0, 12, 0],
        ["Incandescent bulbs", "Lighting", 60, 3, 3.0, 12, 0],
        ["TV", "Electronics", 100, 2, 4.0, 12, 8],
        ["Desktop / laptop", "Electronics", 120, 2, 6.0, 12, 4],
        ["Router / smart hub", "Electronics", 12, 1, 24.0, 12, 0],
        ["EV charger", "Transport", 7200, 1, 1.5, 12, 2],
    ],
    columns=["Appliance", "Category", "Watts", "Qty", "Hours/day", "Months/yr", "Standby W"],
)

DAYS_PER_MONTH = 30.4


def annual_kwh(df: pd.DataFrame) -> pd.Series:
    """Active use for the months it runs + standby draw for the remaining hours all year."""
    active = df["Watts"] * df["Hours/day"] / 1000 * DAYS_PER_MONTH * df["Months/yr"]
    idle_hours = (24 - df["Hours/day"]).clip(lower=0)
    standby = df["Standby W"] * idle_hours / 1000 * DAYS_PER_MONTH * 12
    return (active + standby) * df["Qty"]


# ---------- Sidebar: household & tariff ----------
with st.sidebar:
    st.header("🏠 Household")
    occupants = st.number_input("Occupants", 1, 12, 3)
    area = st.number_input("Home size (m²)", 20, 600, 110, step=5)
    st.header("💰 Tariff")
    currency = st.text_input("Currency symbol", "$")
    rate = st.number_input(f"Rate ({currency}/kWh)", 0.01, 2.0, 0.16, step=0.01)
    fixed = st.number_input(f"Fixed monthly fee ({currency})", 0.0, 100.0, 10.0, step=1.0)
    co2 = st.number_input("Grid CO₂ (kg/kWh)", 0.0, 1.5, 0.39, step=0.01)

st.title("⚡ Smart Home Energy Estimator")
st.caption("Edit the table below – add, remove or tweak appliances. Results update live.")

# ---------- Appliance table ----------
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
)

df = edited.dropna(subset=["Appliance"]).fillna(0).copy()
df["Category"] = df["Category"].replace(0, "Other")
df["kWh/yr"] = annual_kwh(df)

# ---------- Scenario: smart upgrades ----------
st.subheader("🧠 What-if upgrades")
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

# ---------- Results ----------
def cost_of(kwh: float, shifted: float = 0, disc: float = 0) -> float:
    eff_rate = rate * (1 - shifted / 100 * disc / 100)
    return kwh * eff_rate + fixed * 12


base_kwh, scn_kwh = df["kWh/yr"].sum(), scn["kWh/yr"].sum()
base_cost, scn_cost = cost_of(base_kwh), cost_of(scn_kwh, shift, offpeak_disc)

st.subheader("📊 Your estimate")
m1, m2 = st.columns(2)
m1.metric("Monthly usage", f"{scn_kwh / 12:,.0f} kWh", f"{(scn_kwh - base_kwh) / 12:,.0f} kWh" if scn_kwh != base_kwh else None, delta_color="inverse")
m2.metric("Monthly bill", f"{currency}{scn_cost / 12:,.2f}", f"{currency}{(scn_cost - base_cost) / 12:,.2f}" if scn_cost != base_cost else None, delta_color="inverse")
m3, m4 = st.columns(2)
m3.metric("Yearly cost", f"{currency}{scn_cost:,.0f}")
m4.metric("Yearly CO₂", f"{scn_kwh * co2 / 1000:,.2f} t")

if scn_cost < base_cost:
    st.success(f"Upgrades save about **{currency}{base_cost - scn_cost:,.0f}/year** "
               f"and **{(base_kwh - scn_kwh) * co2:,.0f} kg CO₂**.")

st.caption(f"≈ {scn_kwh / occupants:,.0f} kWh/person/yr · {scn_kwh / area:,.0f} kWh/m²/yr")

tab1, tab2 = st.tabs(["By category", "Top appliances"])
with tab1:
    st.bar_chart(scn.groupby("Category")["kWh/yr"].sum().sort_values(), horizontal=True)
with tab2:
    top = scn.groupby("Appliance")["kWh/yr"].sum().sort_values(ascending=False).head(8)
    st.bar_chart(top, horizontal=True)

# ---------- Smart tips ----------
st.subheader("💡 Personalised tips")
tips = []
sb = (df["Standby W"] * (24 - df["Hours/day"]).clip(lower=0) / 1000 * DAYS_PER_MONTH * 12 * df["Qty"]).sum()
if sb / max(base_kwh, 1) > 0.05:
    tips.append(f"Standby draw wastes ~{sb:,.0f} kWh/yr ({currency}{sb * rate:,.0f}). Try smart plugs.")
inc = df[df["Appliance"].str.contains("incandescent", case=False)]["kWh/yr"].sum()
if inc > 0:
    tips.append(f"Swapping incandescent bulbs to LED could save ~{inc * 0.85:,.0f} kWh/yr.")
h = df[df["Category"] == "Heating & Cooling"]["kWh/yr"].sum()
if h / max(base_kwh, 1) > 0.25:
    tips.append(f"Heating/cooling is {h / base_kwh:.0%} of your use – a smart thermostat could save 10–15%.")
if not df[df["Appliance"].str.contains("EV", case=False)].empty:
    tips.append("Schedule EV charging and laundry overnight if your tariff has off-peak rates.")
for t in tips or ["Your usage looks well balanced. 🎉"]:
    st.write("• " + t)

st.download_button("⬇️ Download breakdown (CSV)", scn.round(1).to_csv(index=False), "energy_breakdown.csv", "text/csv")

# Run with:  pip install streamlit pandas && streamlit run energy_estimator.py
