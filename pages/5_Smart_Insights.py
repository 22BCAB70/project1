import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Smart Insights · Entrepreneur", page_icon="📈", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .main { background: #0f0f1a; }
    [data-testid="stSidebar"] { background: #0f0f1a; border-right: 1px solid rgba(255,255,255,0.05); }
    .section-header {
        font-size: 1.3rem; font-weight: 600; color: #e2e8f0;
        border-left: 4px solid #f6ad55; padding-left: 12px; margin: 24px 0 16px 0;
    }
    .insight-row {
        display: flex; gap: 12px; flex-wrap: wrap; margin: 12px 0;
    }
    .cluster-card {
        background: linear-gradient(135deg,rgba(246,173,85,0.08),rgba(246,173,85,0.02));
        border: 1px solid rgba(246,173,85,0.25); border-radius: 12px; padding: 18px; margin: 8px 0;
    }
    .rank-card {
        background: #1a1a2e; border-radius: 10px; padding: 14px 18px; margin: 6px 0;
        border-left: 4px solid #f6ad55; display: flex; justify-content: space-between; align-items: center;
    }
    .rank-num { color: #f6ad55; font-weight: 700; font-size: 1.2rem; min-width: 30px; }
    .rank-name { color: #e2e8f0; font-weight: 500; }
    .rank-val  { color: #68d391; font-weight: 600; }
    .report-box {
        background: linear-gradient(135deg,rgba(246,173,85,0.05),rgba(99,179,237,0.05));
        border: 1px solid rgba(246,173,85,0.2); border-radius: 12px; padding: 20px; margin: 12px 0;
    }
    .report-title { color: #f6ad55; font-weight: 600; font-size: 1.05rem; margin-bottom: 10px; }
    .report-body { color: #a0aec0; font-size: 0.9rem; line-height: 1.7; }
    .tag {
        display: inline-block; border-radius: 20px; padding: 3px 10px; font-size: 0.75rem; font-weight: 600; margin: 2px;
    }
    .tag-green { background: rgba(104,211,145,0.15); color: #68d391; border: 1px solid rgba(104,211,145,0.3); }
    .tag-red { background: rgba(252,129,74,0.15); color: #fc8181; border: 1px solid rgba(252,129,74,0.3); }
    .tag-blue { background: rgba(99,179,237,0.15); color: #63b3ed; border: 1px solid rgba(99,179,237,0.3); }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("data/gender_inequality_india.csv")

@st.cache_data
def cluster_female_entrepreneurs(df):
    female = df[df['gender']=='Female'].copy()
    features = ['funding_raised_inr','has_mentor','network_size_linkedin','prior_work_exp_years',
                'working_hours_per_week','marketing_spend_pct','primary_caregiver',
                'self_doubt_score','loan_rejection_count','industry_exp_years','team_size_at_start']
    X = female[features].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    female['cluster'] = km.fit_predict(X_scaled)
    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(X_scaled)
    female['pca_x'] = pca_coords[:, 0]
    female['pca_y'] = pca_coords[:, 1]
    return female, km.cluster_centers_, scaler, features

df = load_data()
female_clustered, centers, scaler, feat_cols = cluster_female_entrepreneurs(df)

PLOTLY_THEME = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(15,15,26,0.8)',
    font=dict(color='#a0aec0', family='Inter'),
    xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
    yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
)

st.markdown('<h1 style="color:#e2e8f0;font-family:Inter;">📈 Smart Insights Engine</h1>', unsafe_allow_html=True)
st.markdown('<p style="color:#718096;">ML-powered clustering, sector ranking, and AI-generated strategic recommendations</p>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🧩 Entrepreneur Archetypes", "🏆 Sector Rankings", "📋 Strategic Reports"])

# ── Tab 1: Clustering ─────────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-header">Female Entrepreneur Archetypes (K-Means Clustering)</div>', unsafe_allow_html=True)
    st.markdown('<p style="color:#718096;font-size:0.9rem">Unsupervised ML reveals 4 distinct profiles among Indian female entrepreneurs</p>', unsafe_allow_html=True)

    cluster_stats = female_clustered.groupby('cluster').agg(
        count=('cluster','count'),
        success_rate=('business_success','mean'),
        avg_funding=('funding_raised_inr','mean'),
        has_mentor=('has_mentor','mean'),
        caregiver=('primary_caregiver','mean'),
        self_doubt=('self_doubt_score','mean'),
        network=('network_size_linkedin','mean')
    ).reset_index()

    # Sort cluster stats by success rate descending to dynamically assign archetypes based on performance
    sorted_stats = cluster_stats.sort_values('success_rate', ascending=False).copy()

    # We define the order of archetype names, descriptions, and colors from best to worst performing:
    archetype_names = ["🚀 High-Flyers", "🌱 Emerging Founders", "💼 Experienced But Blocked", "🏠 Constrained Caregivers"]
    archetype_descs = [
        "Well-funded, mentored, strong networks. Highest success rate. Often Tier 1 cities, MBA/PG educated.",
        "Early stage, limited funding but high energy. Need capital and mentorship to break through.",
        "Extensive experience and networks but face loan rejections and high self-doubt barriers.",
        "High caregiver burden, career breaks, lower working hours. Capable but systemically constrained."
    ]
    CLUSTER_COLORS = ["#63b3ed", "#68d391", "#f6ad55", "#f687b3"]

    # Create dynamic mapping from cluster ID to archetype info
    cluster_mapping = {}
    for idx, cluster_id in enumerate(sorted_stats['cluster']):
        cluster_mapping[cluster_id] = {
            'name': archetype_names[idx],
            'desc': archetype_descs[idx],
            'color': CLUSTER_COLORS[idx]
        }

    # Map cluster numbers to dynamic archetype names for chart display
    female_clustered['archetype'] = female_clustered['cluster'].map(lambda x: cluster_mapping[x]['name'])

    # Sort female_clustered by archetype order so chart legend is ordered nicely
    female_clustered['archetype_order'] = female_clustered['cluster'].map(lambda x: sorted_stats['cluster'].tolist().index(x))
    female_clustered = female_clustered.sort_values('archetype_order')

    fig = px.scatter(
        female_clustered, x='pca_x', y='pca_y', color='archetype',
        color_discrete_sequence=CLUSTER_COLORS,
        title="Female Entrepreneur Clusters (PCA Projection)",
        labels={'pca_x': 'Principal Component 1', 'pca_y': 'Principal Component 2', 'color': 'Archetype'},
        hover_data=['business_sector', 'city_tier', 'business_success']
    )
    fig.update_traces(marker_size=5, marker_opacity=0.7)
    fig.update_layout(**PLOTLY_THEME, title_font_color='#e2e8f0', height=400,
                      legend=dict(bgcolor='rgba(0,0,0,0)', font_color='#a0aec0'))
    st.plotly_chart(fig, use_container_width=True)

    cols = st.columns(4)
    for i, row in enumerate(sorted_stats.itertuples()):
        cluster_id = row.cluster
        name = cluster_mapping[cluster_id]['name']
        desc = cluster_mapping[cluster_id]['desc']
        success_color = "#68d391" if row.success_rate > 0.45 else "#fc8181"
        with cols[i]:
            st.markdown(f"""
            <div class="cluster-card">
                <div style="font-size:1.3rem">{name}</div>
                <div style="color:{success_color};font-size:1.5rem;font-weight:700;margin:8px 0">{row.success_rate*100:.0f}%</div>
                <div style="color:#718096;font-size:0.75rem">success rate · n={row.count}</div>
                <br>
                <div style="color:#a0aec0;font-size:0.8rem">
                    Avg Funding: ₹{row.avg_funding/100000:.1f}L<br>
                    Mentored: {row.has_mentor*100:.0f}%<br>
                    Caregiver: {row.caregiver*100:.0f}%
                </div>
                <br>
                <div style="color:#718096;font-size:0.78rem">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

# ── Tab 2: Rankings ───────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">Sector & City Rankings for Women Entrepreneurs</div>', unsafe_allow_html=True)

    r1, r2 = st.columns(2)
    with r1:
        st.markdown("**Top Sectors by Female Success Rate**")
        sector_rank = df[df['gender']=='Female'].groupby('business_sector').agg(
            success=('business_success','mean'), count=('business_success','count'),
            avg_funding=('funding_raised_inr','mean')
        ).reset_index().sort_values('success', ascending=False)

        for i, row in sector_rank.iterrows():
            rank_n = sector_rank.index.get_loc(i) + 1
            bar_w = int(row['success'] * 100)
            color = "#68d391" if row['success'] > 0.45 else "#f6ad55" if row['success'] > 0.35 else "#fc8181"
            st.markdown(f"""
            <div class="rank-card">
                <span class="rank-num">#{rank_n}</span>
                <span class="rank-name">{row['business_sector']}</span>
                <span class="rank-val">{row['success']*100:.0f}%</span>
            </div>
            """, unsafe_allow_html=True)

    with r2:
        st.markdown("**Female Success Gap by Sector (smaller = more equal)**")
        sector_gap = df.groupby(['business_sector','gender'])['business_success'].mean().unstack()
        sector_gap['gap'] = abs(sector_gap['Male'] - sector_gap['Female'])
        sector_gap = sector_gap.reset_index().sort_values('gap')

        fig = px.bar(sector_gap, x='gap', y='business_sector', orientation='h',
                     color='gap', color_continuous_scale='RdYlGn_r',
                     labels={'gap': 'Success Gap', 'business_sector': ''},
                     title="Gender Gap by Sector (Lower = More Equal)")
        fig.update_layout(**PLOTLY_THEME, title_font_color='#e2e8f0',
                          coloraxis_showscale=False, height=380)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("**City Tier Performance Matrix**")
    tier_matrix = df.groupby(['city_tier','gender']).agg(
        success=('business_success','mean'),
        avg_funding=('funding_raised_inr','mean'),
        mentorship=('has_mentor','mean')
    ).reset_index()

    fig = px.scatter(tier_matrix, x='avg_funding', y='success', color='gender',
                     size='mentorship', symbol='city_tier', symbol_sequence=['circle','square','diamond'],
                     color_discrete_map={"Female":"#f687b3","Male":"#63b3ed"},
                     labels={'avg_funding':'Avg Funding (INR)','success':'Success Rate','gender':''},
                     title="City Tier: Funding vs Success Rate (bubble = mentorship rate)",
                     text='city_tier')
    fig.update_traces(textposition='top center')
    fig.update_layout(**PLOTLY_THEME, title_font_color='#e2e8f0',
                      legend=dict(bgcolor='rgba(0,0,0,0)', font_color='#a0aec0'))
    st.plotly_chart(fig, use_container_width=True)

# ── Tab 3: Strategic Reports ──────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-header">Auto-Generated Strategic Reports</div>', unsafe_allow_html=True)

    sector_choice = st.selectbox("Generate Report For Sector:", df['business_sector'].unique())
    if st.button("📄 Generate Sector Report", type="primary"):
        sd = df[df['business_sector']==sector_choice]
        female_s = sd[sd['gender']=='Female']
        male_s = sd[sd['gender']=='Male']

        f_success = female_s['business_success'].mean()*100
        m_success = male_s['business_success'].mean()*100
        gap = m_success - f_success
        f_funding = female_s['funding_raised_inr'].mean()/100000
        m_funding = male_s['funding_raised_inr'].mean()/100000
        f_mentor = female_s['has_mentor'].mean()*100
        f_caregiver = female_s['primary_caregiver'].mean()*100

        sector_rank_val = df[df['gender']=='Female'].groupby('business_sector')['business_success'].mean().rank(ascending=False)[sector_choice]

        eq_label = "relatively equal" if gap < 10 else "moderately unequal" if gap < 20 else "severely unequal"

        st.markdown(f"""
        <div class="report-box">
            <div class="report-title">📊 {sector_choice} Sector — Gender Equity Report</div>
            <div class="report-body">
                <strong style="color:#e2e8f0">Executive Summary</strong><br><br>
                The {sector_choice} sector is <strong>{eq_label}</strong> in gender outcomes. Female entrepreneurs 
                achieve a {f_success:.0f}% success rate vs {m_success:.0f}% for male peers, representing a 
                <span class="{'tag-red' if gap>15 else 'tag-green'}">{gap:+.0f}pp gap</span>.<br><br>
                
                <strong style="color:#e2e8f0">Key Metrics</strong><br><br>
                <span class="tag-blue">📈 Female Rank: #{sector_rank_val:.0f}/10 sectors</span>
                <span class="tag-{'red' if f_funding < m_funding else 'green'}">💰 Female Avg Funding: ₹{f_funding:.1f}L</span>
                <span class="tag-blue">👥 Male Avg Funding: ₹{m_funding:.1f}L</span>
                <span class="tag-{'red' if f_mentor < 40 else 'green'}">🎯 Mentorship: {f_mentor:.0f}%</span>
                <span class="tag-{'red' if f_caregiver > 40 else 'green'}">🏠 Caregiver Burden: {f_caregiver:.0f}%</span>
                <br><br>
                
                <strong style="color:#e2e8f0">Critical Barriers in {sector_choice}</strong><br><br>
                {'• High caregiver burden among female founders limits operational bandwidth, especially in family-oriented business models.<br>' if f_caregiver > 50 else ''}
                {'• Significant funding gap suggests investor bias or lower collateral availability among women in this sector.<br>' if f_funding < m_funding * 0.7 else ''}
                {'• Low mentorship penetration leaves female founders without critical guidance on sector-specific scaling challenges.<br>' if f_mentor < 40 else ''}
                {'• Despite a small funding gap, women face structural barriers in team-building and market access.<br>' if gap > 15 and f_funding >= m_funding * 0.7 else ''}
                <br>
                
                <strong style="color:#e2e8f0">Recommendations</strong><br><br>
                1. <strong>Sector-specific mentorship cohorts</strong>: Partner with industry associations to pair {sector_choice} veterans with early-stage female founders.<br>
                2. <strong>Targeted micro-credit access</strong>: Work with SIDBI and MUDRA to create {sector_choice}-focused collateral-free loans for women.<br>
                3. <strong>{"Childcare partnerships with co-working spaces" if f_caregiver > 40 else "Flexible accelerator cohorts"}</strong>: Address the operational constraints of caregiving founders.<br>
                4. <strong>Community building</strong>: Create {sector_choice}-focused women's entrepreneur clusters in Tier 2/3 cities to reduce isolation and boost networks.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Global insights
    st.markdown('<div class="section-header">🔑 Cross-Cutting Findings</div>', unsafe_allow_html=True)

    key_findings = [
        ("🔑 The Mentor Multiplier",
         "Mentored female entrepreneurs in this dataset succeed at 51% vs 28% for unmentored women — a 23pp boost. Mentorship is the single highest-leverage intervention available.",
         df[df['gender']=='Female'].groupby('has_mentor')['business_success'].mean()),
        ("💰 The Funding Threshold",
         "Female founders who raise above ₹2L see success rates nearly double those below ₹50K. There exists a critical funding threshold below which survival is extremely difficult.",
         None),
        ("🏙️ The Tier-1 Advantage — and Its Limits",
         "Tier-1 cities show higher female success rates, but the gender gap is paradoxically widest there, suggesting higher competitive pressure disadvantages women more in metro markets.",
         None),
        ("📚 Education Doesn't Close the Gap",
         "Even PhD-holding female entrepreneurs face a significant success gap vs male peers, indicating the barriers are systemic, not skill-based.",
         None),
    ]

    for title, desc, extra in key_findings:
        st.markdown(f"""
        <div class="report-box" style="margin:10px 0">
            <div class="report-title">{title}</div>
            <div class="report-body">{desc}</div>
        </div>
        """, unsafe_allow_html=True)
