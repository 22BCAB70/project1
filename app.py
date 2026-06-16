import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="EquiLaunch India",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .main { background: #0f0f1a; }
    [data-testid="stSidebar"] { background: #0f0f1a !important; border-right: 1px solid rgba(255,255,255,0.07); }
    [data-testid="stSidebarNav"] a { color: #a0aec0 !important; font-size: 0.9rem; }
    [data-testid="stSidebarNav"] a:hover { color: #63b3ed !important; }

    .hero-banner {
        background: linear-gradient(135deg, #0d1117 0%, #161b22 40%, #0f3460 100%);
        border: 1px solid rgba(99,179,237,0.25);
        border-radius: 20px;
        padding: 50px 40px;
        margin-bottom: 28px;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    .hero-banner::before {
        content: '';
        position: absolute;
        top: -60%;
        left: -30%;
        width: 160%;
        height: 220%;
        background: radial-gradient(ellipse at 60% 40%, rgba(99,179,237,0.07) 0%, transparent 65%),
                    radial-gradient(ellipse at 30% 60%, rgba(159,122,234,0.05) 0%, transparent 60%);
    }
    .hero-title {
        font-size: 3.4rem;
        font-weight: 700;
        background: linear-gradient(90deg, #63b3ed 0%, #9f7aea 50%, #f687b3 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
        line-height: 1.1;
        position: relative;
    }
    .hero-subtitle {
        font-size: 1.1rem;
        color: #8892a4;
        margin-top: 14px;
        font-weight: 300;
        letter-spacing: 0.02em;
        position: relative;
    }
    .gap-badge {
        background: linear-gradient(135deg, rgba(246,135,179,0.18), rgba(246,135,179,0.05));
        border: 1px solid rgba(246,135,179,0.4);
        border-radius: 30px;
        padding: 6px 18px;
        color: #f687b3;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
        margin-top: 16px;
        position: relative;
    }
    .stat-card {
        background: linear-gradient(135deg, #161b22, #1a1f2e);
        border-radius: 14px;
        padding: 22px 16px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.06);
        transition: border-color 0.3s;
    }
    .stat-card:hover { border-color: rgba(99,179,237,0.3); }
    .stat-number { font-size: 2.2rem; font-weight: 700; line-height: 1; }
    .stat-label { color: #6b7280; font-size: 0.78rem; margin-top: 6px; letter-spacing: 0.04em; text-transform: uppercase; }
    .stat-sub { color: #4a5568; font-size: 0.72rem; margin-top: 3px; }

    .feature-grid { display: grid; grid-template-columns: repeat(5,1fr); gap: 12px; margin-top: 4px; }
    .feature-card {
        background: linear-gradient(135deg, #161b22, #1a1f2e);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 14px;
        padding: 20px 16px;
        transition: all 0.25s ease;
        cursor: pointer;
    }
    .feature-card:hover { border-color: rgba(99,179,237,0.4); transform: translateY(-3px); box-shadow: 0 8px 30px rgba(99,179,237,0.08); }
    .feature-icon { font-size: 1.8rem; margin-bottom: 10px; }
    .feature-title { color: #e2e8f0; font-weight: 600; font-size: 0.95rem; }
    .feature-desc { color: #6b7280; font-size: 0.78rem; margin-top: 5px; line-height: 1.5; }

    .section-label { color: #4a5568; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.1em; font-weight: 600; margin: 28px 0 12px; }

    .pink { color: #f687b3; }
    .blue { color: #63b3ed; }
    .purple { color: #9f7aea; }
    .green { color: #68d391; }
    .orange { color: #f6ad55; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("data/gender_inequality_india.csv")

df = load_data()

female_success = df[df['gender']=='Female']['business_success'].mean() * 100
male_success   = df[df['gender']=='Male']['business_success'].mean() * 100
gap            = male_success - female_success
avg_funding_f  = df[df['gender']=='Female']['funding_raised_inr'].mean() / 100000
avg_funding_m  = df[df['gender']=='Male']['funding_raised_inr'].mean() / 100000
funding_gap_pct = (avg_funding_m - avg_funding_f) / avg_funding_m * 100

st.markdown("""
<div class="hero-banner">
    <h1 class="hero-title">⚖️ Female Entrepreneur Prediction</h1>
    <p class="hero-subtitle">Decoding Gender Inequality in Indian Entrepreneurship &nbsp;·&nbsp; AI-Powered &nbsp;·&nbsp; Data-Driven &nbsp;·&nbsp; Actionable</p>
    <span class="gap-badge">🔴 20-Point Gender Success Gap Identified Across 2,000 Entrepreneurs</span>
</div>
""", unsafe_allow_html=True)

# ── Stats row ──────────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Key Metrics at a Glance</div>', unsafe_allow_html=True)
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown('<div class="stat-card"><div class="stat-number blue">2,000</div><div class="stat-label">Entrepreneurs</div><div class="stat-sub">900 Female · 1,100 Male</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="stat-card"><div class="stat-number pink">{female_success:.0f}%</div><div class="stat-label">Female Success Rate</div><div class="stat-sub">Out of 900 female founders</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="stat-card"><div class="stat-number blue">{male_success:.0f}%</div><div class="stat-label">Male Success Rate</div><div class="stat-sub">Out of 1,100 male founders</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="stat-card"><div class="stat-number purple">{gap:.0f} pts</div><div class="stat-label">Gender Success Gap</div><div class="stat-sub">Female trails male by this much</div></div>', unsafe_allow_html=True)
with c5:
    st.markdown(f'<div class="stat-card"><div class="stat-number orange">{funding_gap_pct:.0f}%</div><div class="stat-label">Funding Deficit</div><div class="stat-sub">Female raises less than male</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Feature cards ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Platform Features — Use the Sidebar to Navigate</div>', unsafe_allow_html=True)
features = [
    ("📊", "Dashboard",          "Explore inequality patterns across sectors, cities & funding brackets"),
    ("🤖", "Success Predictor",  "Enter your profile — AI predicts your success probability"),
    ("🔍", "Bias Analyzer",      "Statistically quantify gender biases with significance tests"),
    ("💡", "Policy Simulator",   "Simulate government interventions and project their impact"),
    ("📈", "Smart Insights",     "ML clustering reveals entrepreneur archetypes & sector reports"),
]
cols = st.columns(5)
for col, (icon, title, desc) in zip(cols, features):
    with col:
        st.markdown(f'<div class="feature-card"><div class="feature-icon">{icon}</div><div class="feature-title">{title}</div><div class="feature-desc">{desc}</div></div>', unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown('<p style="text-align:center;color:#2d3748;font-size:0.78rem;">EquiLaunch India · Built for Hackathon · Powered by Gradient Boosting ML + Streamlit</p>', unsafe_allow_html=True)
