# ============================================================
# INSURANCE CLAIM FRAUD DETECTION
# STREAMLIT APP  —  STEPPER FLOW + EXPLAINABLE RESULTS
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import date

# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------

st.set_page_config(
    page_title="Insurance Claim Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------
# GLOBAL THEME / CSS
# ------------------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

:root{
    --bg-0:#0B1120;
    --bg-1:#0F172A;
    --panel:#131C31;
    --panel-border:rgba(148,163,184,0.12);
    --accent:#22D3EE;
    --accent-2:#818CF8;
    --danger:#F87171;
    --danger-glow:rgba(248,113,113,0.25);
    --success:#34D399;
    --success-glow:rgba(52,211,153,0.25);
    --text-1:#E5E9F0;
    --text-2:#94A3B8;
}

html, body, [class*="css"]{
    font-family:'Inter', sans-serif;
    color: var(--text-1);
}

/* App background: vivid floating color blobs so glass panels have something to refract */
.stApp{
    background:
        radial-gradient(circle at 10% 8%, rgba(34,211,238,0.20), transparent 32%),
        radial-gradient(circle at 88% 12%, rgba(129,140,248,0.18), transparent 38%),
        radial-gradient(circle at 25% 75%, rgba(52,211,153,0.10), transparent 35%),
        radial-gradient(circle at 92% 80%, rgba(248,113,113,0.09), transparent 38%),
        linear-gradient(180deg, var(--bg-0) 0%, var(--bg-1) 100%);
    background-attachment: fixed;
}

/* Hide default streamlit chrome clutter */
#MainMenu, footer {visibility:hidden;}
header[data-testid="stHeader"]{background:transparent;}

/* Frosted glass mixin, applied by hand to each surface below */
.glass, .hero, div[data-testid="stVerticalBlockBorderWrapper"],
.result-card, .reco-box, .pill, .factor-row, .review-card,
section[data-testid="stSidebar"] > div,
div[data-baseweb="select"] > div, input[type="number"], input[type="text"],
div[data-testid="stDateInput"] input, div[data-testid="stDataFrame"]{
    -webkit-backdrop-filter: blur(18px) saturate(160%);
    backdrop-filter: blur(18px) saturate(160%);
}

/* ---------------- HERO BANNER ---------------- */
.hero{
    padding: 30px 32px;
    border-radius: 20px;
    background: linear-gradient(135deg, rgba(255,255,255,0.09), rgba(255,255,255,0.03));
    border: 1px solid rgba(255,255,255,0.14);
    box-shadow:
        inset 0 1px 0 rgba(255,255,255,0.25),
        inset 0 0 40px rgba(255,255,255,0.03),
        0 20px 50px rgba(0,0,0,0.35);
    margin-bottom: 8px;
    position: relative;
    overflow: hidden;
}
.hero::before{
    content:"";
    position:absolute; top:-1px; left:6%;
    width: 88%; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.6), transparent);
}
.hero::after{
    content:"";
    position:absolute; inset:0;
    background: radial-gradient(circle at 90% -10%, rgba(34,211,238,0.22), transparent 55%);
}
.hero h1{
    font-size: 30px;
    font-weight: 800;
    margin: 0;
    background: linear-gradient(90deg, #E5E9F0 20%, var(--accent) 60%, var(--accent-2) 100%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    letter-spacing: -0.5px;
}
.hero p{
    color: var(--text-2);
    margin-top: 6px;
    font-size: 15px;
}
.badge-row{
    margin-top: 14px;
    display:flex;
    gap:10px;
    flex-wrap:wrap;
}
.pill{
    font-family:'JetBrains Mono', monospace;
    font-size: 11.5px;
    font-weight:600;
    padding: 6px 14px;
    border-radius: 999px;
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.16);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.2);
    color: var(--text-2);
    letter-spacing: 0.3px;
}
.pill span{ color: var(--accent); }

/* ---------------- STEPPER ---------------- */
.stepper{
    display:flex;
    align-items:center;
    gap: 0;
    margin: 22px 0 6px 0;
    padding: 4px 6px;
}
.step-item{
    display:flex;
    align-items:center;
    gap: 10px;
    flex: 1;
}
.step-circle{
    width: 32px; height: 32px;
    min-width: 32px;
    border-radius: 50%;
    display:flex; align-items:center; justify-content:center;
    font-size: 13px;
    font-weight: 700;
    font-family:'JetBrains Mono', monospace;
    border: 1px solid rgba(255,255,255,0.16);
    background: rgba(255,255,255,0.04);
    color: var(--text-2);
    transition: all 0.25s ease;
}
.step-item.done .step-circle{
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    color: #06111F;
    border-color: transparent;
    box-shadow: 0 0 14px rgba(34,211,238,0.4);
}
.step-item.active .step-circle{
    background: rgba(34,211,238,0.15);
    border-color: var(--accent);
    color: var(--accent);
    box-shadow: 0 0 0 4px rgba(34,211,238,0.12);
}
.step-label{
    font-size: 12.5px;
    font-weight: 600;
    color: var(--text-2);
    white-space: nowrap;
}
.step-item.active .step-label{ color: var(--text-1); }
.step-item.done .step-label{ color: var(--accent); }
.step-line{
    flex:1;
    height: 2px;
    background: rgba(255,255,255,0.1);
    margin: 0 6px;
    border-radius: 2px;
    overflow:hidden;
}
.step-line.done-line{
    background: linear-gradient(90deg, var(--accent), var(--accent-2));
}

/* ---------------- SECTION HEADERS ---------------- */
.section-title{
    display:flex;
    align-items:center;
    gap: 10px;
    margin: 22px 0 14px 0;
}
.section-title .icon-chip{
    width: 36px; height: 36px;
    border-radius: 11px;
    background: linear-gradient(135deg, rgba(34,211,238,0.22), rgba(129,140,248,0.16));
    border: 1px solid rgba(255,255,255,0.16);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.25), 0 6px 16px rgba(0,0,0,0.25);
    -webkit-backdrop-filter: blur(10px);
    backdrop-filter: blur(10px);
    display:flex; align-items:center; justify-content:center;
    font-size: 16px;
}
.section-title h3{
    margin:0;
    font-size: 17px;
    font-weight: 700;
    color: var(--text-1);
    letter-spacing: -0.2px;
}
.section-title .sub{
    margin: -2px 0 0 0;
    font-size: 12.5px;
    color: var(--text-2);
}
.section-title .rule{
    flex:1;
    height:1px;
    background: linear-gradient(90deg, var(--panel-border), transparent);
}

/* ---------------- CARD CONTAINERS ---------------- */
div[data-testid="stVerticalBlockBorderWrapper"]{
    background: linear-gradient(160deg, rgba(255,255,255,0.06), rgba(255,255,255,0.015)) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 18px !important;
    padding: 10px 10px 4px 10px;
    box-shadow:
        inset 0 1px 0 rgba(255,255,255,0.14),
        0 12px 32px rgba(0,0,0,0.28) !important;
    position: relative;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover{
    border-color: rgba(34,211,238,0.28) !important;
    box-shadow:
        inset 0 1px 0 rgba(255,255,255,0.18),
        0 16px 40px rgba(0,0,0,0.32) !important;
}

/* ---------------- INPUT WIDGETS ---------------- */
label{
    color: var(--text-2) !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}

div[data-baseweb="select"] > div,
input[type="number"],
input[type="text"],
div[data-testid="stDateInput"] input{
    background: linear-gradient(160deg, rgba(255,255,255,0.06), rgba(255,255,255,0.02)) !important;
    border: 1px solid rgba(255,255,255,0.14) !important;
    border-radius: 10px !important;
    color: var(--text-1) !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.12) !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

div[data-baseweb="select"] > div:hover,
input[type="number"]:hover,
input[type="text"]:hover{
    border-color: rgba(34,211,238,0.5) !important;
}

div[data-baseweb="select"] > div:focus-within,
input[type="number"]:focus,
input[type="text"]:focus{
    border-color: rgba(34,211,238,0.7) !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.12), 0 0 0 3px rgba(34,211,238,0.15) !important;
}

/* the select/date popovers should feel like glass too */
div[data-baseweb="popover"] div[role="listbox"],
div[data-baseweb="calendar"]{
    background: rgba(15,23,42,0.85) !important;
    -webkit-backdrop-filter: blur(20px) saturate(160%) !important;
    backdrop-filter: blur(20px) saturate(160%) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
}

.stSlider [data-baseweb="slider"] > div > div{
    background: var(--accent) !important;
}

/* ---------------- BUTTONS ---------------- */
.stButton > button{
    background: linear-gradient(90deg, var(--accent), var(--accent-2)) !important;
    color: #06111F !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 12px 0 !important;
    font-size: 15.5px !important;
    letter-spacing: 0.2px;
    box-shadow: 0 8px 24px rgba(34,211,238,0.18);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton > button:hover{
    transform: translateY(-1px);
    box-shadow: 0 10px 28px rgba(34,211,238,0.3);
}
/* secondary (Back) button styling via kind param */
button[kind="secondary"]{
    background: rgba(255,255,255,0.05) !important;
    color: var(--text-1) !important;
    border: 1px solid rgba(255,255,255,0.16) !important;
    box-shadow: none !important;
}
button[kind="secondary"]:hover{
    border-color: rgba(255,255,255,0.3) !important;
    transform: none !important;
}

/* ---------------- DOWNLOAD BUTTON ---------------- */
.stDownloadButton > button{
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid var(--panel-border) !important;
    color: var(--text-1) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

/* ---------------- RESULT CARDS ---------------- */
.result-card{
    border-radius: 20px;
    padding: 28px 30px;
    border: 1px solid rgba(255,255,255,0.16);
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap: 24px;
    flex-wrap: wrap;
    position: relative;
    overflow: hidden;
}
.result-card::before{
    content:"";
    position:absolute; top:-1px; left:5%;
    width: 90%; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.55), transparent);
}
.result-fraud{
    background: linear-gradient(135deg, rgba(248,113,113,0.16), rgba(255,255,255,0.03));
    box-shadow: 0 0 60px var(--danger-glow) inset, inset 0 1px 0 rgba(255,255,255,0.15), 0 20px 50px rgba(0,0,0,0.3);
}
.result-genuine{
    background: linear-gradient(135deg, rgba(52,211,153,0.16), rgba(255,255,255,0.03));
    box-shadow: 0 0 60px var(--success-glow) inset, inset 0 1px 0 rgba(255,255,255,0.15), 0 20px 50px rgba(0,0,0,0.3);
}
.result-left .tag{
    font-family:'JetBrains Mono', monospace;
    font-size: 12px;
    letter-spacing: 1px;
    text-transform: uppercase;
    font-weight: 700;
}
.result-fraud .tag{ color: var(--danger); }
.result-genuine .tag{ color: var(--success); }

.result-left h2{
    margin: 6px 0 0 0;
    font-size: 26px;
    font-weight: 800;
}
.result-fraud h2{ color: #FCA5A5; }
.result-genuine h2{ color: #6EE7B7; }

.result-right{
    text-align:right;
}
.result-right .pct{
    font-family:'JetBrains Mono', monospace;
    font-size: 40px;
    font-weight: 800;
}
.result-fraud .pct{ color: var(--danger); }
.result-genuine .pct{ color: var(--success); }
.result-right .pct-label{
    color: var(--text-2);
    font-size: 12px;
    margin-top: -4px;
}

/* progress bar restyle */
.stProgress > div > div > div{
    background: linear-gradient(90deg, var(--accent), var(--accent-2)) !important;
}

/* recommendation box */
.reco-box{
    margin-top: 16px;
    border-radius: 14px;
    padding: 18px 20px;
    border: 1px solid rgba(255,255,255,0.12);
    background: linear-gradient(160deg, rgba(255,255,255,0.05), rgba(255,255,255,0.015));
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.12), 0 10px 24px rgba(0,0,0,0.22);
}
.reco-box h4{
    margin:0 0 8px 0;
    font-size: 14px;
    color: var(--text-1);
}
.reco-box ul{
    margin: 0;
    padding-left: 18px;
    color: var(--text-2);
    font-size: 13.5px;
    line-height: 1.7;
}

/* ---------------- EXPLAINABILITY FACTORS ---------------- */
.factor-row{
    display:flex;
    align-items:center;
    gap: 14px;
    padding: 12px 16px;
    margin-bottom: 8px;
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.1);
    background: linear-gradient(160deg, rgba(255,255,255,0.045), rgba(255,255,255,0.01));
}
.factor-rank{
    font-family:'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--text-2);
    width: 18px;
}
.factor-name{
    flex: 0 0 220px;
    font-size: 13.5px;
    font-weight: 600;
    color: var(--text-1);
}
.factor-value{
    flex: 0 0 110px;
    font-family:'JetBrains Mono', monospace;
    font-size: 12px;
    color: var(--text-2);
}
.factor-bar-track{
    flex: 1;
    height: 8px;
    border-radius: 6px;
    background: rgba(255,255,255,0.06);
    overflow: hidden;
    position: relative;
}
.factor-bar-fill{
    height: 100%;
    border-radius: 6px;
}
.factor-bar-fill.up{ background: linear-gradient(90deg, #F87171, #FCA5A5); }
.factor-bar-fill.down{ background: linear-gradient(90deg, #34D399, #6EE7B7); }
.factor-bar-fill.neutral{ background: linear-gradient(90deg, var(--accent), var(--accent-2)); }
.factor-dir{
    flex: 0 0 26px;
    text-align:center;
    font-size: 14px;
}

/* ---------------- REVIEW CARD ---------------- */
.review-card{
    border-radius: 16px;
    padding: 16px 20px;
    border: 1px solid rgba(255,255,255,0.12);
    background: linear-gradient(160deg, rgba(255,255,255,0.05), rgba(255,255,255,0.015));
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.12);
    margin-bottom: 12px;
}
.review-card h5{
    margin: 0 0 10px 0;
    font-size: 13px;
    color: var(--accent);
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.review-grid{
    display:grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px 18px;
}
.review-grid .k{ color: var(--text-2); font-size: 13px; }
.review-grid .v{ color: var(--text-1); font-size: 13px; font-weight: 600; text-align:right; }

/* dataframe */
div[data-testid="stDataFrame"]{
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.1);
    border-radius: 12px;
    overflow: hidden;
}

/* sidebar */
section[data-testid="stSidebar"]{
    background: linear-gradient(180deg, rgba(13,21,38,0.65), rgba(10,15,29,0.75));
    border-right: 1px solid rgba(255,255,255,0.1);
}
section[data-testid="stSidebar"] > div{
    background: transparent !important;
}

</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# LOAD FILES
# ------------------------------------------------------------

model = joblib.load("Data Processing/ML_Outputs/fraud_model.pkl")

encoders = joblib.load("Data Processing/label_encoders.pkl")

feature_columns = joblib.load(
    "Data Processing/ML_Outputs/feature_columns.pkl"
)

# ------------------------------------------------------------
# STEP DEFINITIONS
# ------------------------------------------------------------

STEPS = [
    {"key": "customer", "label": "Customer", "icon": "👤"},
    {"key": "policy",   "label": "Policy",   "icon": "📑"},
    {"key": "vehicle",  "label": "Vehicle",  "icon": "🚗"},
    {"key": "accident", "label": "Accident", "icon": "🚨"},
    {"key": "claim",    "label": "Claim",    "icon": "💰"},
    {"key": "review",   "label": "Review",   "icon": "🔍"},
]

if "step_idx" not in st.session_state:
    st.session_state.step_idx = 0

if "predicted" not in st.session_state:
    st.session_state.predicted = False

# ------------------------------------------------------------
# DEFAULT FIELD VALUES (persisted in session_state)
# ------------------------------------------------------------

DEFAULTS = {
    "age": 30, "gender": "Female", "occupation": "Banker", "annual_income": 500000,
    "district": "Chennai", "city": "Chennai", "pincode": 600001,
    "policy_type": "Comprehensive", "premium_amount": 25000, "coverage_amount": 500000,
    "vehicle_type": "Car", "vehicle_brand": "Hyundai", "vehicle_model": "i20",
    "vehicle_year": 2022, "vehicle_value": 800000,
    "accident_date": date.today(), "claim_date": date.today(),
    "accident_time": "Morning", "road_type": "City Road", "weather": "Sunny",
    "police_report": "No", "witness_count": 2,
    "hospital": "Coimbatore Medical College Hospital",
    "garage": "Bosch Car Service", "repair_cost": 50000, "medical_cost": 10000,
    "total_claim": 60000, "previous_claims": 0, "previous_fraud": "No",
    "investigator": "No",
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🛡️ Fraud Shield")
    st.caption("ML-powered claim risk assessment")
    st.markdown("---")
    st.markdown(
        "**How it works**\n\n"
        "1. Walk through Customer → Policy → Vehicle → Accident → Claim\n"
        "2. Review everything on the final step\n"
        "3. Click **Predict Fraud** to get a risk score with explanations"
    )
    st.markdown("---")
    st.caption("Model: Gradient-boosted classifier")
    st.caption("Output: Fraud / Genuine probability + top contributing factors")

# ------------------------------------------------------------
# HERO HEADER
# ------------------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🛡️ Insurance Claim Fraud Detection</h1>
    <p>Predict whether an insurance claim is <b>Fraudulent</b> or <b>Genuine</b> using Machine Learning.</p>
    <div class="badge-row">
        <div class="pill">STATUS <span>● LIVE MODEL</span></div>
        <div class="pill">SCOPE <span>Motor Insurance — Tamil Nadu</span></div>
        <div class="pill">MODE <span>Single Claim Assessment</span></div>
    </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# STEPPER HEADER
# ------------------------------------------------------------

def render_stepper(current_idx):
    parts = ['<div class="stepper">']
    for i, step in enumerate(STEPS):
        state = "done" if i < current_idx else ("active" if i == current_idx else "")
        circle = "✓" if i < current_idx else str(i + 1)
        parts.append(f'''
        <div class="step-item {state}">
            <div class="step-circle">{circle}</div>
            <div class="step-label">{step["icon"]} {step["label"]}</div>
        </div>
        ''')
        if i < len(STEPS) - 1:
            line_state = "done-line" if i < current_idx else ""
            parts.append(f'<div class="step-line {line_state}"></div>')
    parts.append('</div>')
    st.markdown("".join(parts), unsafe_allow_html=True)

render_stepper(st.session_state.step_idx)

current_key = STEPS[st.session_state.step_idx]["key"]

# ------------------------------------------------------------
# STEP: CUSTOMER
# ------------------------------------------------------------

if current_key == "customer":

    st.markdown("""
    <div class="section-title">
        <div class="icon-chip">👤</div>
        <div><h3>Customer Details</h3><p class="sub">Who is filing this claim?</p></div>
        <div class="rule"></div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        c1, c2 = st.columns(2)

        with c1:
            st.number_input("Age", 18, 100, key="age")
            st.selectbox("Gender", ["Female", "Male"], key="gender")
            st.selectbox(
                "Occupation",
                ["Banker","Business","Doctor","Driver","Electrician",
                 "Engineer","Farmer","Student","Teacher"],
                key="occupation"
            )
            st.number_input("Annual Income", key="annual_income")

        with c2:
            st.selectbox(
                "District",
                ["Chennai","Coimbatore","Dindigul","Erode","Madurai",
                 "Salem","Thanjavur","Tiruchirappalli","Tiruppur","Vellore"],
                key="district"
            )
            st.selectbox(
                "City",
                ["Chennai","Coimbatore","Dindigul","Erode","Madurai",
                 "Salem","Thanjavur","Tiruchirappalli","Tiruppur","Vellore"],
                key="city"
            )
            st.number_input("Pincode", key="pincode")

# ------------------------------------------------------------
# STEP: POLICY
# ------------------------------------------------------------

elif current_key == "policy":

    st.markdown("""
    <div class="section-title">
        <div class="icon-chip">📑</div>
        <div><h3>Policy Details</h3><p class="sub">What coverage does this policy provide?</p></div>
        <div class="rule"></div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            st.selectbox(
                "Policy Type",
                ["Commercial","Comprehensive","Third Party","Zero Depreciation"],
                key="policy_type"
            )
            st.number_input("Premium Amount", key="premium_amount")
        with c2:
            st.number_input("Coverage Amount", key="coverage_amount")

# ------------------------------------------------------------
# STEP: VEHICLE
# ------------------------------------------------------------

elif current_key == "vehicle":

    st.markdown("""
    <div class="section-title">
        <div class="icon-chip">🚗</div>
        <div><h3>Vehicle Details</h3><p class="sub">Which vehicle was involved?</p></div>
        <div class="rule"></div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            st.selectbox("Vehicle Type", ["Bike","Car","SUV"], key="vehicle_type")
            st.selectbox(
                "Vehicle Brand",
                ["Hyundai","Mahindra","Maruti Suzuki","Tata","Toyota"],
                key="vehicle_brand"
            )
            st.selectbox(
                "Vehicle Model",
                ["Altroz","Baleno","Brezza","Creta","Fortuner","Glanza",
                 "Innova Hycross","Nexon","Punch","Scorpio N","Swift",
                 "Thar","Venue","XUV700","i20"],
                key="vehicle_model"
            )
        with c2:
            st.number_input("Vehicle Year", 1990, 2030, key="vehicle_year")
            st.number_input("Vehicle Value", key="vehicle_value")

# ------------------------------------------------------------
# STEP: ACCIDENT
# ------------------------------------------------------------

elif current_key == "accident":

    st.markdown("""
    <div class="section-title">
        <div class="icon-chip">🚨</div>
        <div><h3>Accident Details</h3><p class="sub">What happened, when, and where?</p></div>
        <div class="rule"></div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            st.date_input("Accident Date", key="accident_date")
            st.date_input("Claim Date", key="claim_date")
            st.selectbox(
                "Accident Time",
                ["Morning","Afternoon","Evening","Night"],
                key="accident_time"
            )
        with c2:
            st.selectbox(
                "Road Type",
                ["City Road","National Highway","State Highway","Village Road"],
                key="road_type"
            )
            st.selectbox(
                "Weather",
                ["Sunny","Cloudy","Rainy","Heavy Rain","Foggy"],
                key="weather"
            )
            st.selectbox("Police Report", ["No","Yes"], key="police_report")
            st.slider("Witness Count", 0, 10, key="witness_count")

    if st.session_state.claim_date < st.session_state.accident_date:
        st.error("❌ Claim Date cannot be earlier than Accident Date.")

# ------------------------------------------------------------
# STEP: CLAIM
# ------------------------------------------------------------

elif current_key == "claim":

    st.markdown("""
    <div class="section-title">
        <div class="icon-chip">💰</div>
        <div><h3>Claim Details</h3><p class="sub">Costs, history, and verification status</p></div>
        <div class="rule"></div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            st.selectbox(
                "Hospital",
                ["Coimbatore Medical College Hospital","Government Rajaji Hospital",
                 "Govt HQ Hospital Dindigul","Rajiv Gandhi Govt General Hospital"],
                key="hospital"
            )
            st.selectbox(
                "Garage",
                ["Bosch Car Service","Hyundai Service Centre","Mahindra First Choice",
                 "Maruti Suzuki Arena","Tata Motors Service"],
                key="garage"
            )
            st.number_input("Repair Cost", min_value=0, key="repair_cost")
            st.number_input("Medical Cost", min_value=0, key="medical_cost")
        with c2:
            st.number_input("Total Claim Amount", min_value=0, key="total_claim")
            st.number_input("Previous Claims", min_value=0, max_value=20, key="previous_claims")
            st.selectbox("Previous Fraud History", ["No","Yes"], key="previous_fraud")
            st.selectbox("Investigator Assigned", ["No","Yes"], key="investigator")

    if st.session_state.total_claim > st.session_state.coverage_amount:
        st.warning("⚠ Total claim amount exceeds the policy's coverage amount — flag for review.")

# ------------------------------------------------------------
# STEP: REVIEW + PREDICT
# ------------------------------------------------------------

elif current_key == "review":

    st.markdown("""
    <div class="section-title">
        <div class="icon-chip">🔍</div>
        <div><h3>Review & Predict</h3><p class="sub">Confirm the details below, then run the model</p></div>
        <div class="rule"></div>
    </div>
    """, unsafe_allow_html=True)

    s = st.session_state

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        st.markdown(f"""
        <div class="review-card">
            <h5>👤 Customer</h5>
            <div class="review-grid">
                <div class="k">Age</div><div class="v">{s.age}</div>
                <div class="k">Gender</div><div class="v">{s.gender}</div>
                <div class="k">Occupation</div><div class="v">{s.occupation}</div>
                <div class="k">City</div><div class="v">{s.city}</div>
            </div>
        </div>
        <div class="review-card">
            <h5>📑 Policy</h5>
            <div class="review-grid">
                <div class="k">Type</div><div class="v">{s.policy_type}</div>
                <div class="k">Premium</div><div class="v">₹{s.premium_amount:,.0f}</div>
                <div class="k">Coverage</div><div class="v">₹{s.coverage_amount:,.0f}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with rc2:
        st.markdown(f"""
        <div class="review-card">
            <h5>🚗 Vehicle</h5>
            <div class="review-grid">
                <div class="k">Brand / Model</div><div class="v">{s.vehicle_brand} {s.vehicle_model}</div>
                <div class="k">Type</div><div class="v">{s.vehicle_type}</div>
                <div class="k">Year</div><div class="v">{s.vehicle_year}</div>
                <div class="k">Value</div><div class="v">₹{s.vehicle_value:,.0f}</div>
            </div>
        </div>
        <div class="review-card">
            <h5>🚨 Accident</h5>
            <div class="review-grid">
                <div class="k">Date</div><div class="v">{s.accident_date}</div>
                <div class="k">Claim Date</div><div class="v">{s.claim_date}</div>
                <div class="k">Time / Weather</div><div class="v">{s.accident_time} / {s.weather}</div>
                <div class="k">Police Report</div><div class="v">{s.police_report}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with rc3:
        st.markdown(f"""
        <div class="review-card">
            <h5>💰 Claim</h5>
            <div class="review-grid">
                <div class="k">Total Claim</div><div class="v">₹{s.total_claim:,.0f}</div>
                <div class="k">Repair Cost</div><div class="v">₹{s.repair_cost:,.0f}</div>
                <div class="k">Medical Cost</div><div class="v">₹{s.medical_cost:,.0f}</div>
                <div class="k">Previous Claims</div><div class="v">{s.previous_claims}</div>
                <div class="k">Prior Fraud Flag</div><div class="v">{s.previous_fraud}</div>
                <div class="k">Investigator</div><div class="v">{s.investigator}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    predict = st.button("🔍 Predict Fraud", use_container_width=True, type="primary")

    if predict:

        if s.claim_date < s.accident_date:
            st.error("❌ Claim Date cannot be earlier than Accident Date. Go back to the Accident step to fix this.")
            st.stop()

        # ----------------------------
        # Feature Engineering
        # ----------------------------
        policy_duration = 365
        claim_delay = (s.claim_date - s.accident_date).days
        accident_month = s.accident_date.month
        accident_day = s.accident_date.day
        claim_month = s.claim_date.month
        days_to_report = claim_delay

        # ----------------------------
        # Encode Categorical Values
        # ----------------------------
        gender_enc = encoders["Gender"].transform([s.gender])[0]
        occupation_enc = encoders["Occupation"].transform([s.occupation])[0]
        district_enc = encoders["District"].transform([s.district])[0]
        city_enc = encoders["City"].transform([s.city])[0]
        policy_type_enc = encoders["Policy_Type"].transform([s.policy_type])[0]
        vehicle_type_enc = encoders["Vehicle_Type"].transform([s.vehicle_type])[0]
        vehicle_brand_enc = encoders["Vehicle_Brand"].transform([s.vehicle_brand])[0]
        vehicle_model_enc = encoders["Vehicle_Model"].transform([s.vehicle_model])[0]
        accident_time_enc = encoders["Accident_Time"].transform([s.accident_time])[0]
        road_type_enc = encoders["Road_Type"].transform([s.road_type])[0]
        weather_enc = encoders["Weather"].transform([s.weather])[0]
        police_report_enc = encoders["Police_Report"].transform([s.police_report])[0]
        hospital_enc = encoders["Hospital_Name"].transform([s.hospital])[0]
        garage_enc = encoders["Garage_Name"].transform([s.garage])[0]
        previous_fraud_enc = encoders["Previous_Fraud_History"].transform([s.previous_fraud])[0]
        investigator_enc = encoders["Investigator_Assigned"].transform([s.investigator])[0]

        # ----------------------------
        # Create Input Data
        # ----------------------------
        input_data = {
            "Age": s.age,
            "Gender": gender_enc,
            "Occupation": occupation_enc,
            "Annual_Income": s.annual_income,
            "District": district_enc,
            "City": city_enc,
            "Pincode": s.pincode,
            "Policy_Type": policy_type_enc,
            "Premium_Amount": s.premium_amount,
            "Coverage_Amount": s.coverage_amount,
            "Vehicle_Type": vehicle_type_enc,
            "Vehicle_Brand": vehicle_brand_enc,
            "Vehicle_Model": vehicle_model_enc,
            "Vehicle_Year": s.vehicle_year,
            "Vehicle_Value": s.vehicle_value,
            "Days_to_Report": days_to_report,
            "Accident_Time": accident_time_enc,
            "Road_Type": road_type_enc,
            "Weather": weather_enc,
            "Police_Report": police_report_enc,
            "Witness_Count": s.witness_count,
            "Hospital_Name": hospital_enc,
            "Garage_Name": garage_enc,
            "Repair_Cost": s.repair_cost,
            "Medical_Cost": s.medical_cost,
            "Total_Claim_Amount": s.total_claim,
            "Previous_Claims": s.previous_claims,
            "Previous_Fraud_History": previous_fraud_enc,
            "Investigator_Assigned": investigator_enc,
            "Policy_Duration": policy_duration,
            "Claim_Delay": claim_delay,
            "Accident_Month": accident_month,
            "Accident_Day": accident_day,
            "Claim_Month": claim_month
        }

        input_df = pd.DataFrame([input_data])
        input_df = input_df[feature_columns]

        # ----------------------------
        # Prediction
        # ----------------------------
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]
        fraud_probability = float(probability[1] * 100)
        genuine_probability = float(probability[0] * 100)

        st.session_state.predicted = True
        st.session_state.last_prediction = prediction
        st.session_state.last_fraud_prob = fraud_probability
        st.session_state.last_genuine_prob = genuine_probability
        st.session_state.last_input_df = input_df

    # ----------------------------
    # RENDER RESULT (persists across reruns once predicted)
    # ----------------------------
    if st.session_state.predicted:

        prediction = st.session_state.last_prediction
        fraud_probability = st.session_state.last_fraud_prob
        genuine_probability = st.session_state.last_genuine_prob
        input_df = st.session_state.last_input_df

        st.markdown("""
        <div class="section-title">
            <div class="icon-chip">📊</div>
            <div><h3>Prediction Result</h3></div>
            <div class="rule"></div>
        </div>
        """, unsafe_allow_html=True)

        if prediction == 1:
            st.markdown(f"""
            <div class="result-card result-fraud">
                <div class="result-left">
                    <div class="tag">⚠ High Risk Signal</div>
                    <h2>🚨 Fraudulent Claim</h2>
                </div>
                <div class="result-right">
                    <div class="pct">{fraud_probability:.2f}%</div>
                    <div class="pct-label">Fraud Probability</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.progress(fraud_probability / 100)

            st.markdown("""
            <div class="reco-box">
                <h4>Recommendation</h4>
                <ul>
                    <li>Investigate the claim carefully</li>
                    <li>Verify all submitted documents</li>
                    <li>Review repair bills and police reports</li>
                    <li>Manual verification is recommended</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card result-genuine">
                <div class="result-left">
                    <div class="tag">✓ Low Risk Signal</div>
                    <h2>✅ Genuine Claim</h2>
                </div>
                <div class="result-right">
                    <div class="pct">{genuine_probability:.2f}%</div>
                    <div class="pct-label">Genuine Probability</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.progress(genuine_probability / 100)

            st.markdown("""
            <div class="reco-box">
                <h4>Recommendation</h4>
                <ul>
                    <li>Claim appears genuine</li>
                    <li>Continue normal claim verification</li>
                    <li>Proceed with approval if documents are valid</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        # ----------------------------
        # EXPLAINABILITY: top contributing factors
        # ----------------------------

        st.markdown("""
        <div class="section-title">
            <div class="icon-chip">🧠</div>
            <div><h3>Why this score?</h3><p class="sub">Top factors the model weighed most heavily for this claim</p></div>
            <div class="rule"></div>
        </div>
        """, unsafe_allow_html=True)

        explanation_rows = None
        method_note = ""

        # Try SHAP first for a true per-claim, directional explanation
        try:
            import shap
            explainer = shap.TreeExplainer(model)
            shap_out = explainer.shap_values(input_df)

            if isinstance(shap_out, list):
                sv = np.array(shap_out[1][0])
            else:
                arr = np.array(shap_out)
                sv = arr[0, :, 1] if arr.ndim == 3 else arr[0]

            contrib = pd.Series(sv, index=input_df.columns)
            top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(5)

            max_abs = top.abs().max() or 1.0
            explanation_rows = []
            for feat, val in top.items():
                direction = "up" if val > 0 else "down"
                arrow = "▲" if val > 0 else "▼"
                width_pct = max(8, (abs(val) / max_abs) * 100)
                raw_val = input_df.iloc[0][feat]
                explanation_rows.append((feat, raw_val, direction, arrow, width_pct))
            method_note = "Directional impact estimated with SHAP — red pushes toward fraud, green pushes toward genuine."

        except Exception:
            # Fallback: global feature importance (no direction, still useful signal)
            if hasattr(model, "feature_importances_"):
                feat_imp = pd.Series(model.feature_importances_, index=input_df.columns)
                top = feat_imp.sort_values(ascending=False).head(5)
                max_val = top.max() or 1.0
                explanation_rows = []
                for feat, val in top.items():
                    raw_val = input_df.iloc[0][feat]
                    width_pct = max(8, (val / max_val) * 100)
                    explanation_rows.append((feat, raw_val, "neutral", "●", width_pct))
                method_note = "Showing the model's overall most influential fields (SHAP unavailable — install `shap` for per-claim direction)."

        if explanation_rows:
            for rank, (feat, raw_val, direction, arrow, width_pct) in enumerate(explanation_rows, start=1):
                display_name = feat.replace("_", " ")
                st.markdown(f"""
                <div class="factor-row">
                    <div class="factor-rank">#{rank}</div>
                    <div class="factor-name">{display_name}</div>
                    <div class="factor-value">value: {raw_val}</div>
                    <div class="factor-bar-track">
                        <div class="factor-bar-fill {direction}" style="width:{width_pct:.0f}%"></div>
                    </div>
                    <div class="factor-dir">{arrow}</div>
                </div>
                """, unsafe_allow_html=True)
            st.caption(method_note)
        else:
            st.info("This model type doesn't expose feature importances, so a factor breakdown isn't available.")

        # ----------------------------
        # Download Report
        # ----------------------------
        report = pd.DataFrame({
            "Prediction": ["Fraud" if prediction == 1 else "Genuine"],
            "Fraud Probability (%)": [round(fraud_probability, 2)],
            "Genuine Probability (%)": [round(genuine_probability, 2)]
        })
        csv = report.to_csv(index=False)

        st.download_button(
            "📥 Download Prediction Report",
            data=csv,
            file_name="Prediction_Report.csv",
            mime="text/csv"
        )

# ------------------------------------------------------------
# NAVIGATION (Back / Next)
# ------------------------------------------------------------

st.write("")
nav1, nav2, nav3 = st.columns([1, 3, 1])

with nav1:
    if st.session_state.step_idx > 0:
        if st.button("← Back", use_container_width=True, type="secondary"):
            st.session_state.step_idx -= 1
            st.session_state.predicted = False
            st.rerun()

with nav3:
    if st.session_state.step_idx < len(STEPS) - 1:
        if st.button("Next →", use_container_width=True, type="secondary"):
            st.session_state.step_idx += 1
            st.rerun()
