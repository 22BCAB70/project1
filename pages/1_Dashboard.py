import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

st.set_page_config(page_title="Dashboard · Entrepreneur", page_icon="📊", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .main { background: #0f0f1a; }
    [data-testid="stSidebar"] { background: #0f0f1a !important; border-right: 1px solid rgba(255,255,255,0.07); }
    .section-header { font-size: 1.2rem; font-weight: 600; color: #e2e8f0; border-left: 4px solid #63b3ed; padding-left: 12px; margin: 28px 0 14px; }
    .insight-box { background: linear-gradient(135deg,rgba(99,179,237,0.07),rgba(159,122,234,0.07)); border: 1px solid rgba(99,179,237,0.2); border-radius: 10px; padding: 14px 18px; margin: 8px 0; color: #a0aec0; font-size: 0.88rem; line-height: 1.6; }
    .insight-box strong { color: #63b3ed; }
    .page-title { font-size: 2rem; font-weight: 700; color: #e2e8f0; margin-bottom: 4px; }
    .page-sub { color: #6b7280; font-size: 0.9rem; margin-bottom: 20px; }
    .filter-row { background: #161b22; border: 1px solid rgba(255,255,255,0.06); border-radius: 12px; padding: 16px 20px; margin-bottom: 20px; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("data/gender_inequality_india.csv")

df = load_data()
COLORS = {"Female": "#f687b3", "Male": "#63b3ed"}
T = dict(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,17,23,0.9)',
         font=dict(color='#a0aec0', family='Inter'),
         xaxis=dict(gridcolor='rgba(255,255,255,0.04)', linecolor='rgba(255,255,255,0.08)', showgrid=True),
         yaxis=dict(gridcolor='rgba(255,255,255,0.04)', linecolor='rgba(255,255,255,0.08)', showgrid=True),
         title_font=dict(color='#e2e8f0', size=14))

st.markdown('<div class="page-title">📊 Inequality Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Visual exploration of gender disparities across India\'s entrepreneurship landscape</div>', unsafe_allow_html=True)

# Filters
with st.container():
    st.markdown('<div class="filter-row">', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    with f1:
        sector_filter = st.multiselect("Filter by Sector", df['business_sector'].unique(), default=df['business_sector'].unique())
    with f2:
        tier_filter = st.multiselect("Filter by City Tier", df['city_tier'].unique(), default=df['city_tier'].unique())
    with f3:
        edu_filter = st.multiselect("Filter by Education", df['education_level'].unique(), default=df['education_level'].unique())
    st.markdown('</div>', unsafe_allow_html=True)

dff = df[df['business_sector'].isin(sector_filter) & df['city_tier'].isin(tier_filter) & df['education_level'].isin(edu_filter)]

if dff.empty:
    st.warning("⚠️ No data available for the selected filters. Please select at least one sector, city tier, and education level.")
    st.stop()


# ── Row 1 ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Success Rate Analysis</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)

with c1:
    sr = dff.groupby('gender')['business_success'].mean().reset_index()
    sr['rate'] = sr['business_success'] * 100
    fig = px.bar(sr, x='gender', y='rate', color='gender', color_discrete_map=COLORS,
                 labels={'rate': 'Success Rate (%)', 'gender': ''},
                 text=sr['rate'].apply(lambda x: f"{x:.1f}%"))
    fig.update_traces(textposition='outside', marker_line_width=0, width=0.4)
    fig.update_layout(**T, showlegend=False, title="Overall Success Rate by Gender",
                      yaxis_range=[0, 80])
    st.plotly_chart(fig, use_container_width=True)

with c2:
    sec = dff.groupby(['business_sector','gender'])['business_success'].mean().reset_index()
    sec['rate'] = sec['business_success'] * 100
    fig = px.bar(sec, x='business_sector', y='rate', color='gender', barmode='group',
                 color_discrete_map=COLORS, labels={'rate':'Success Rate (%)','business_sector':'Sector','gender':''},
                 title="Success Rate by Sector & Gender")
    fig.update_layout(**T, xaxis_tickangle=-30, legend=dict(bgcolor='rgba(0,0,0,0)', font_color='#a0aec0'))
    st.plotly_chart(fig, use_container_width=True)

# ── Row 2 ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Funding Inequality</div>', unsafe_allow_html=True)
c3, c4 = st.columns(2)

with c3:
    fig = px.violin(dff, x='gender', y='funding_raised_inr', color='gender',
                    color_discrete_map=COLORS, box=True,
                    labels={'funding_raised_inr': 'Funding Raised (INR)', 'gender': ''},
                    title="Funding Distribution by Gender")
    fig.update_layout(**T, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with c4:
    ft = dff.groupby(['city_tier','gender'])['funding_raised_inr'].mean().reset_index()
    ft['funding_L'] = ft['funding_raised_inr'] / 100000
    fig = px.bar(ft, x='city_tier', y='funding_L', color='gender', barmode='group',
                 color_discrete_map=COLORS,
                 labels={'funding_L': 'Avg Funding (Lakh INR)', 'city_tier': 'City Tier', 'gender': ''},
                 title="Average Funding by City Tier & Gender")
    fig.update_layout(**T, legend=dict(bgcolor='rgba(0,0,0,0)', font_color='#a0aec0'))
    st.plotly_chart(fig, use_container_width=True)

# ── Row 3 ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Social & Systemic Barriers</div>', unsafe_allow_html=True)
c5, c6, c7 = st.columns(3)

with c5:
    cg = dff.groupby('gender')['primary_caregiver'].mean().reset_index()
    cg['pct'] = cg['primary_caregiver'] * 100
    fig = px.bar(cg, x='gender', y='pct', color='gender', color_discrete_map=COLORS,
                 labels={'pct': '% Who Are Primary Caregivers', 'gender': ''},
                 text=cg['pct'].apply(lambda x: f"{x:.0f}%"),
                 title="Primary Caregiver Burden")
    fig.update_traces(textposition='outside', marker_line_width=0, width=0.4)
    fig.update_layout(**T, showlegend=False, yaxis_range=[0,80])
    st.plotly_chart(fig, use_container_width=True)

with c6:
    lr = dff.groupby('gender')['loan_rejection_count'].mean().reset_index()
    fig = px.bar(lr, x='gender', y='loan_rejection_count', color='gender',
                 color_discrete_map=COLORS,
                 labels={'loan_rejection_count': 'Average Number of Rejections', 'gender': ''},
                 text=lr['loan_rejection_count'].apply(lambda x: f"{x:.2f}"),
                 title="Average Loan Rejections by Gender")
    fig.update_traces(textposition='outside', marker_line_width=0, width=0.4)
    fig.update_layout(**T, showlegend=False, yaxis_range=[0, lr['loan_rejection_count'].max()*1.3])
    st.plotly_chart(fig, use_container_width=True)

with c7:
    sd = dff.groupby('gender')['self_doubt_score'].mean().reset_index()
    mn = dff.groupby('gender')['has_mentor'].mean().reset_index()
    mn['pct'] = mn['has_mentor'] * 100
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Avg Self-Doubt Score (1-5)", "Has a Mentor (%)"])
    for g, col in COLORS.items():
        r = sd[sd['gender']==g]
        fig.add_trace(go.Bar(name=g, x=[g], y=r['self_doubt_score'].values, marker_color=col, showlegend=False), row=1, col=1)
        r2 = mn[mn['gender']==g]
        fig.add_trace(go.Bar(name=g, x=[g], y=r2['pct'].values, marker_color=col, showlegend=False), row=1, col=2)
    fig.update_layout(**T, title_text="Mentorship & Self-Doubt Gap")
    fig.update_xaxes(gridcolor='rgba(255,255,255,0.04)')
    fig.update_yaxes(gridcolor='rgba(255,255,255,0.04)')
    st.plotly_chart(fig, use_container_width=True)

# ── Heatmap ────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Female Success Rate Heatmap — Sector vs City</div>', unsafe_allow_html=True)
pivot = dff[dff['gender']=='Female'].groupby(['business_sector','city_tier'])['business_success'].mean().unstack()
fig = go.Figure(go.Heatmap(
    z=pivot.values * 100, x=pivot.columns.tolist(), y=pivot.index.tolist(),
    colorscale='RdYlGn', text=[[f"{v:.0f}%" for v in row] for row in pivot.values * 100],
    texttemplate="%{text}", zmin=0, zmax=100,
    colorbar=dict(title=dict(text="Success %",font=dict(color='#a0aec0')),tickfont=dict(color='#a0aec0'))
))
fig.update_layout(**T, title="Female Business Success Rate by Sector & City Tier", height=360)
st.plotly_chart(fig, use_container_width=True)

# ── Insights ───────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Key Findings</div>', unsafe_allow_html=True)
avg_m = df[df['gender']=='Male']['funding_raised_inr'].mean()
avg_f = df[df['gender']=='Female']['funding_raised_inr'].mean()
funding_gap = (avg_m - avg_f) / avg_m * 100
insights = [
    f"<strong>20-Point Success Gap:</strong> Female entrepreneurs succeed at 38% vs 58% for males — a 20 percentage point gap driven by compounding systemic barriers, not capability.",
    f"<strong>Funding Shortfall:</strong> Male founders raise ₹{avg_m/100000:.1f}L on average vs ₹{avg_f/100000:.1f}L for females — a {funding_gap:.0f}% gap that limits team size, marketing, and survival runway.",
    "<strong>Caregiver Burden:</strong> Female entrepreneurs disproportionately bear primary caregiver responsibilities, directly reducing working hours and mental bandwidth for business.",
    "<strong>Loan Access:</strong> Women face more loan rejections on average, pushing them toward underfunded starts and reducing chances of scaling past the critical first year.",
    "<strong>Mentorship Deficit:</strong> Lower mentorship rates among women compound skills and network gaps — mentored women succeed at nearly 2x the rate of unmentored women in this dataset.",
]
for ins in insights:
    st.markdown(f'<div class="insight-box">💡 {ins}</div>', unsafe_allow_html=True)
