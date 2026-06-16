import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

st.set_page_config(page_title="Bias Analyzer · Entrepreneur", page_icon="🔍", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .main { background: #0f0f1a; }
    [data-testid="stSidebar"] { background: #0f0f1a !important; border-right: 1px solid rgba(255,255,255,0.07); }
    .section-header { font-size: 1.2rem; font-weight: 600; color: #e2e8f0; border-left: 4px solid #f687b3; padding-left: 12px; margin: 28px 0 14px; }
    .page-title { font-size: 2rem; font-weight: 700; color: #e2e8f0; margin-bottom: 4px; }
    .page-sub { color: #6b7280; font-size: 0.9rem; margin-bottom: 20px; }
    .bias-card { border-radius: 12px; padding: 18px; margin: 6px 0;
        background: linear-gradient(135deg,rgba(246,135,179,0.07),rgba(246,135,179,0.02));
        border: 1px solid rgba(246,135,179,0.2); }
    .bias-metric { font-size: 0.72rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 4px; }
    .bias-number { font-size: 1.9rem; font-weight: 700; line-height: 1; }
    .bias-direction { font-size: 0.78rem; margin-top: 4px; }
    .bias-severe   { color: #fc8181; }
    .bias-moderate { color: #f6ad55; }
    .bias-mild     { color: #fbd38d; }
    .bias-none     { color: #68d391; }
    .sig-badge { display: inline-block; border-radius: 20px; padding: 2px 10px; font-size: 0.72rem; font-weight: 600; margin-top: 8px; }
    .sig-yes { background: rgba(252,129,74,0.15); color: #fc8181; border: 1px solid rgba(252,129,74,0.35); }
    .sig-no  { background: rgba(104,211,145,0.15); color: #68d391; border: 1px solid rgba(104,211,145,0.35); }
    .severity-row { display: flex; gap: 8px; margin: 12px 0; flex-wrap: wrap; }
    .sev-chip { border-radius: 20px; padding: 3px 12px; font-size: 0.75rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("data/gender_inequality_india.csv")

df = load_data()
COLORS = {"Female": "#f687b3", "Male": "#63b3ed"}
T = dict(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,17,23,0.9)',
         font=dict(color='#a0aec0',family='Inter'),
         xaxis=dict(gridcolor='rgba(255,255,255,0.04)'),
         yaxis=dict(gridcolor='rgba(255,255,255,0.04)'),
         title_font=dict(color='#e2e8f0',size=14))

st.markdown('<div class="page-title">🔍 Gender Bias Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Statistical detection and quantification of gender biases — with significance testing on every metric</div>', unsafe_allow_html=True)

# ── Bias Scorecard ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Bias Scorecard — 8 Key Dimensions</div>', unsafe_allow_html=True)

# Metric name, column, type, unit label
metrics = [
    ("Business Success Rate", "business_success",      "binary",     "percentage points"),
    ("Funding Raised",        "funding_raised_inr",    "continuous", "percent less for women"),
    ("Loan Rejections",       "loan_rejection_count",  "continuous", "percent more for women"),
    ("Mentorship Access",     "has_mentor",             "binary",     "percentage points"),
    ("Caregiver Burden",      "primary_caregiver",      "binary",     "percentage points"),
    ("Self-Doubt Score",      "self_doubt_score",       "continuous", "percent more for women"),
    ("Network Size",          "network_size_linkedin",  "continuous", "percent less for women"),
    ("Working Hours",         "working_hours_per_week", "continuous", "percent difference"),
]

def compute_bias(col, kind):
    f = df[df['gender']=='Female'][col].dropna()
    m = df[df['gender']=='Male'][col].dropna()
    if kind == 'continuous':
        _, p = stats.ttest_ind(f, m, equal_var=False)
        # relative difference from male baseline
        diff = (f.mean() - m.mean()) / m.mean() * 100
    else:
        ct = pd.crosstab(df['gender'], df[col])
        _, p, _, _ = stats.chi2_contingency(ct)
        # absolute percentage point difference
        diff = (f.mean() - m.mean()) * 100
    return f.mean(), m.mean(), diff, p

cols = st.columns(4)
for i, (name, col, kind, unit) in enumerate(metrics):
    fm, mm, diff, p = compute_bias(col, kind)
    sig = p < 0.05
    adiff = abs(diff)

    if adiff > 25:   sev_cls, sev_lbl = "bias-severe",   "SEVERE"
    elif adiff > 12: sev_cls, sev_lbl = "bias-moderate", "MODERATE"
    elif adiff > 4:  sev_cls, sev_lbl = "bias-mild",     "MILD"
    else:            sev_cls, sev_lbl = "bias-none",      "MINIMAL"

    # Human-readable direction
    if kind == 'binary':
        direction = f"{abs(diff):.1f} point {'advantage' if diff > 0 else 'disadvantage'} for women"
        value_str = f"{adiff:.1f} pts"
    else:
        direction = f"Women have {adiff:.1f}% {'more' if diff > 0 else 'less'} than men"
        value_str = f"{adiff:.1f}%"

    sig_html = '<span class="sig-badge sig-yes">Statistically significant (p&lt;0.05)</span>' if sig else '<span class="sig-badge sig-no">Not statistically significant</span>'

    with cols[i % 4]:
        st.markdown(f"""
        <div class="bias-card">
            <div class="bias-metric">{name}</div>
            <div class="bias-number {sev_cls}">{value_str}</div>
            <div class="bias-direction" style="color:#718096">{direction}</div>
            <div style="margin-top:6px"><span style="background:rgba(252,129,74,0.1);color:#f6ad55;border-radius:4px;padding:2px 7px;font-size:0.7rem;font-weight:600">{sev_lbl}</span></div>
            {sig_html}
        </div>
        """, unsafe_allow_html=True)

# ── Funding Funnel ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Funding Distribution by Bracket</div>', unsafe_allow_html=True)
df['funding_bracket'] = pd.cut(df['funding_raised_inr'],
    bins=[0,50000,150000,500000,1500000,5000001],
    labels=['Under 50K','50K – 1.5L','1.5L – 5L','5L – 15L','Above 15L'])
fd = df.groupby(['funding_bracket','gender']).size().reset_index(name='count')
fig = px.bar(fd, x='funding_bracket', y='count', color='gender', barmode='group',
             color_discrete_map=COLORS,
             labels={'count':'Number of Entrepreneurs','funding_bracket':'Funding Range (INR)','gender':''},
             title="How Many Entrepreneurs Fall in Each Funding Bracket?")
fig.update_layout(**T, legend=dict(bgcolor='rgba(0,0,0,0)',font_color='#a0aec0'))
st.plotly_chart(fig, use_container_width=True)

# ── Intersectionality ──────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Intersectionality — How Barriers Compound</div>', unsafe_allow_html=True)
st.markdown('<p style="color:#718096;font-size:0.85rem;margin-bottom:12px">Gender inequality isn\'t uniform — it compounds differently across education, city, and sector</p>', unsafe_allow_html=True)

c1, c2 = st.columns(2)
with c1:
    eg = df.groupby(['education_level','gender'])['business_success'].mean().unstack()
    eg['gap_pts'] = (eg['Male'] - eg['Female']) * 100
    fig = px.bar(eg.reset_index(), x='education_level', y='gap_pts',
                 color='gap_pts', color_continuous_scale='RdYlGn_r',
                 labels={'gap_pts':'Gender Gap (percentage points)','education_level':'Education Level'},
                 title="Gender Success Gap by Education Level (points)")
    fig.update_layout(**T, coloraxis_showscale=False, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with c2:
    sg = df.groupby(['business_sector','gender'])['business_success'].mean().unstack()
    sg['gap_pts'] = (sg['Male'] - sg['Female']) * 100
    fig = px.bar(sg.reset_index().sort_values('gap_pts', ascending=False),
                 x='business_sector', y='gap_pts',
                 color='gap_pts', color_continuous_scale='RdYlGn_r',
                 labels={'gap_pts':'Gender Gap (percentage points)','business_sector':'Sector'},
                 title="Gender Success Gap by Sector — Most Unequal First")
    fig.update_layout(**T, coloraxis_showscale=False, showlegend=False, xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)

# ── Correlation chart ──────────────────────────────────────────────────────────
st.markdown('<div class="section-header">What Correlates with Success? Female vs Male Comparison</div>', unsafe_allow_html=True)
num_cols = ['funding_raised_inr','has_mentor','network_size_linkedin','prior_work_exp_years',
            'working_hours_per_week','marketing_spend_pct','primary_caregiver','career_break_taken',
            'self_doubt_score','loan_rejection_count','industry_exp_years','team_size_at_start']
display = {
    'funding_raised_inr':'Funding','has_mentor':'Has Mentor','network_size_linkedin':'Network Size',
    'prior_work_exp_years':'Work Exp','working_hours_per_week':'Working Hrs',
    'marketing_spend_pct':'Marketing %','primary_caregiver':'Caregiver Burden',
    'career_break_taken':'Career Break','self_doubt_score':'Self-Doubt',
    'loan_rejection_count':'Loan Rejections','industry_exp_years':'Industry Exp','team_size_at_start':'Team Size'
}
cf = df[df['gender']=='Female'][num_cols+['business_success']].corr()['business_success'].drop('business_success')
cm = df[df['gender']=='Male'][num_cols+['business_success']].corr()['business_success'].drop('business_success')
labels = [display[c] for c in num_cols]

fig = go.Figure()
fig.add_trace(go.Bar(name='Female', x=labels, y=cf.values, marker_color='#f687b3', opacity=0.85))
fig.add_trace(go.Bar(name='Male',   x=labels, y=cm.values, marker_color='#63b3ed', opacity=0.85))
fig.add_hline(y=0, line_color='rgba(255,255,255,0.2)', line_dash='dot')
fig.update_layout(**T, barmode='group', height=380,
                  title="Correlation of Each Factor with Business Success (by Gender)",
                  xaxis_tickangle=-30, legend=dict(bgcolor='rgba(0,0,0,0)',font_color='#a0aec0'),
                  yaxis_title="Correlation Coefficient (positive = helps success)")
st.plotly_chart(fig, use_container_width=True)

st.markdown("""
<div style="background:rgba(246,135,179,0.06);border:1px solid rgba(246,135,179,0.2);border-radius:10px;padding:16px;margin-top:12px">
    <strong style="color:#f687b3">Statistical Note:</strong>
    <span style="color:#8892a4;font-size:0.85rem">
    Continuous variables (funding, network size, etc.) use independent-samples t-tests.
    Binary variables (has mentor, caregiver) use chi-square tests of independence.
    A result is marked significant when p &lt; 0.05, meaning there is less than a 5% probability
    the observed gap is due to random chance. All tests are two-tailed.
    </span>
</div>
""", unsafe_allow_html=True)
