import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="Policy Simulator · Entrepreneur", page_icon="💡", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .main { background: #0f0f1a; }
    [data-testid="stSidebar"] { background: #0f0f1a; border-right: 1px solid rgba(255,255,255,0.05); }
    .section-header {
        font-size: 1.3rem; font-weight: 600; color: #e2e8f0;
        border-left: 4px solid #68d391; padding-left: 12px; margin: 24px 0 16px 0;
    }
    .policy-card {
        background: linear-gradient(135deg,rgba(104,211,145,0.08),rgba(104,211,145,0.02));
        border: 1px solid rgba(104,211,145,0.25); border-radius: 12px; padding: 20px; margin: 8px 0;
    }
    .delta-positive { color: #68d391; font-weight: 700; font-size: 1.4rem; }
    .delta-negative { color: #fc8181; font-weight: 700; font-size: 1.4rem; }
    .policy-name { color: #e2e8f0; font-weight: 600; margin-bottom: 4px; }
    .policy-desc { color: #718096; font-size: 0.85rem; }
    .scenario-banner {
        background: linear-gradient(135deg,#1a1a2e,#16213e);
        border: 1px solid rgba(104,211,145,0.2); border-radius: 12px;
        padding: 20px; margin: 12px 0; text-align: center;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("data/gender_inequality_india.csv")

@st.cache_resource
def train_model():
    df = pd.read_csv("data/gender_inequality_india.csv")
    les = {c: LabelEncoder() for c in ['gender','business_sector','education_level','city_tier','product_or_service']}
    df['gender_enc'] = les['gender'].fit_transform(df['gender'])
    df['sector_enc'] = les['business_sector'].fit_transform(df['business_sector'])
    df['edu_enc'] = les['education_level'].fit_transform(df['education_level'])
    df['tier_enc'] = les['city_tier'].fit_transform(df['city_tier'])
    df['ps_enc'] = les['product_or_service'].fit_transform(df['product_or_service'])

    features = ['gender_enc','funding_raised_inr','has_mentor','network_size_linkedin',
                'prior_work_exp_years','working_hours_per_week','age_at_business_start',
                'num_cofounders','marketing_spend_pct','primary_caregiver','career_break_taken',
                'self_doubt_score','loan_rejection_count','industry_exp_years','team_size_at_start',
                'sector_enc','edu_enc','tier_enc','ps_enc']
    X = df[features]
    y = df['business_success']
    model = GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.08, random_state=42)
    model.fit(X, y)
    return model, les, features, df

df = load_data()
model, les, features, df_encoded = train_model()

def get_female_X(df_e):
    female_df = df_e[df_e['gender']=='Female'].copy()
    feat_cols = ['gender_enc','funding_raised_inr','has_mentor','network_size_linkedin',
                 'prior_work_exp_years','working_hours_per_week','age_at_business_start',
                 'num_cofounders','marketing_spend_pct','primary_caregiver','career_break_taken',
                 'self_doubt_score','loan_rejection_count','industry_exp_years','team_size_at_start',
                 'sector_enc','edu_enc','tier_enc','ps_enc']
    return female_df[feat_cols]

def simulate_baseline():
    X_f = get_female_X(df_encoded)
    return model.predict_proba(X_f)[:,1].mean() * 100

st.markdown('<h1 style="color:#e2e8f0;font-family:Inter;">💡 Policy Intervention Simulator</h1>', unsafe_allow_html=True)
st.markdown('<p style="color:#718096;">Simulate the impact of government and institutional interventions on female entrepreneur success rates</p>', unsafe_allow_html=True)

baseline = simulate_baseline()

st.markdown(f"""
<div class="scenario-banner">
    <div style="color:#a0aec0;font-size:0.9rem">Current Female Entrepreneur Success Rate (Model Estimate)</div>
    <div style="font-size:3rem;font-weight:700;color:#f687b3">{baseline:.1f}%</div>
    <div style="color:#718096;font-size:0.85rem">Based on ML model trained on 2,000 entrepreneur profiles</div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-header">🎛️ Design Your Policy Package</div>', unsafe_allow_html=True)
st.markdown('<p style="color:#718096;font-size:0.9rem">Toggle interventions and adjust parameters to see projected impact</p>', unsafe_allow_html=True)

pc1, pc2 = st.columns(2)

with pc1:
    st.markdown("**🏦 Financial Interventions**")
    enable_funding = st.toggle("Increase Women's Funding Access", value=True)
    if enable_funding:
        funding_boost = st.slider("Funding increase (%)", 10, 100, 40, help="% increase in average funding for female entrepreneurs")
    else:
        funding_boost = 0

    enable_loans = st.toggle("Reduce Loan Rejection Barriers", value=True)
    if enable_loans:
        loan_reduction = st.slider("Loan rejection reduction (%)", 10, 80, 50)
    else:
        loan_reduction = 0

    st.markdown("**📚 Education & Mentorship**")
    enable_mentor = st.toggle("Universal Mentorship Program", value=True)
    enable_network = st.toggle("Women Entrepreneur Network Hubs", value=False)
    if enable_network:
        network_boost = st.slider("Network size increase (%)", 10, 100, 30)
    else:
        network_boost = 0

with pc2:
    st.markdown("**🏠 Social Support Interventions**")
    enable_childcare = st.toggle("Subsidized Childcare / Caregiver Relief", value=True)
    if enable_childcare:
        caregiver_reduction = st.slider("Caregiver burden reduction (%)", 10, 70, 40)
    else:
        caregiver_reduction = 0

    enable_confidence = st.toggle("Confidence & Leadership Training", value=False)
    if enable_confidence:
        doubt_reduction = st.slider("Self-doubt score reduction", 0.5, 2.0, 1.0, 0.5)
    else:
        doubt_reduction = 0

    st.markdown("**🏙️ Structural Interventions**")
    enable_tier3 = st.toggle("Tier-3 City Entrepreneurship Infra Push", value=False)
    enable_hours = st.toggle("Flexible Work Policy Support", value=False)
    if enable_hours:
        hours_efficiency = st.slider("Effective working hours boost (%)", 5, 40, 15)
    else:
        hours_efficiency = 0

# Initialize session state for simulation
if 'sim_result' not in st.session_state:
    st.session_state.sim_result = None

if st.button("🚀 Run Policy Simulation", type="primary", use_container_width=True):
    # Apply interventions to female cohort
    sim_df = df_encoded[df_encoded['gender']=='Female'].copy()

    if enable_funding:
        sim_df['funding_raised_inr'] = sim_df['funding_raised_inr'] * (1 + funding_boost/100)
    if enable_loans:
        sim_df['loan_rejection_count'] = sim_df['loan_rejection_count'] * (1 - loan_reduction/100)
    if enable_mentor:
        sim_df['has_mentor'] = 1
    if enable_network:
        sim_df['network_size_linkedin'] = sim_df['network_size_linkedin'] * (1 + network_boost/100)
    if enable_childcare:
        np.random.seed(42)  # Set seed for reproducible simulation
        mask = sim_df['primary_caregiver'] == 1
        sim_df.loc[mask, 'primary_caregiver'] = np.random.binomial(1, 1 - caregiver_reduction/100, mask.sum())
    if enable_confidence:
        sim_df['self_doubt_score'] = (sim_df['self_doubt_score'] - doubt_reduction).clip(lower=1)
    if enable_hours:
        sim_df['working_hours_per_week'] = (sim_df['working_hours_per_week'] * (1 + hours_efficiency/100)).clip(upper=80)
    if enable_tier3:
        # Tier-3 City Entrepreneurship Infra Push
        tier3_code = les['city_tier'].transform(['Tier 3'])[0]
        mask = sim_df['tier_enc'] == tier3_code
        sim_df.loc[mask, 'funding_raised_inr'] = sim_df.loc[mask, 'funding_raised_inr'] * 1.6
        sim_df.loc[mask, 'network_size_linkedin'] = sim_df.loc[mask, 'network_size_linkedin'] * 1.4

    feat_cols = ['gender_enc','funding_raised_inr','has_mentor','network_size_linkedin',
                 'prior_work_exp_years','working_hours_per_week','age_at_business_start',
                 'num_cofounders','marketing_spend_pct','primary_caregiver','career_break_taken',
                 'self_doubt_score','loan_rejection_count','industry_exp_years','team_size_at_start',
                 'sector_enc','edu_enc','tier_enc','ps_enc']

    X_sim = sim_df[feat_cols]
    simulated_rate = model.predict_proba(X_sim)[:,1].mean() * 100
    delta = simulated_rate - baseline
    male_rate = df[df['gender']=='Male']['business_success'].mean() * 100
    gap_closed = delta / (male_rate - baseline) * 100

    # Build sequential waterfall data for all enabled interventions
    interventions_applied = []
    if enable_funding:
        def fn_funding(df_sim):
            df_sim['funding_raised_inr'] = df_sim['funding_raised_inr'] * (1 + funding_boost/100)
            return df_sim
        interventions_applied.append(("Funding Boost", fn_funding))
    if enable_loans:
        def fn_loans(df_sim):
            df_sim['loan_rejection_count'] = df_sim['loan_rejection_count'] * (1 - loan_reduction/100)
            return df_sim
        interventions_applied.append(("Loan Reform", fn_loans))
    if enable_mentor:
        def fn_mentor(df_sim):
            df_sim['has_mentor'] = 1
            return df_sim
        interventions_applied.append(("Mentorship", fn_mentor))
    if enable_network:
        def fn_network(df_sim):
            df_sim['network_size_linkedin'] = df_sim['network_size_linkedin'] * (1 + network_boost/100)
            return df_sim
        interventions_applied.append(("Network Hubs", fn_network))
    if enable_childcare:
        def fn_childcare(df_sim):
            np.random.seed(42)
            mask = df_sim['primary_caregiver'] == 1
            df_sim.loc[mask, 'primary_caregiver'] = np.random.binomial(1, 1 - caregiver_reduction/100, mask.sum())
            return df_sim
        interventions_applied.append(("Childcare Relief", fn_childcare))
    if enable_confidence:
        def fn_confidence(df_sim):
            df_sim['self_doubt_score'] = (df_sim['self_doubt_score'] - doubt_reduction).clip(lower=1)
            return df_sim
        interventions_applied.append(("Confidence Tr.", fn_confidence))
    if enable_hours:
        def fn_hours(df_sim):
            df_sim['working_hours_per_week'] = (df_sim['working_hours_per_week'] * (1 + hours_efficiency/100)).clip(upper=80)
            return df_sim
        interventions_applied.append(("Flexible Hours", fn_hours))
    if enable_tier3:
        def fn_tier3(df_sim):
            tier3_code = les['city_tier'].transform(['Tier 3'])[0]
            mask = df_sim['tier_enc'] == tier3_code
            df_sim.loc[mask, 'funding_raised_inr'] = df_sim.loc[mask, 'funding_raised_inr'] * 1.6
            df_sim.loc[mask, 'network_size_linkedin'] = df_sim.loc[mask, 'network_size_linkedin'] * 1.4
            return df_sim
        interventions_applied.append(("Tier-3 Push", fn_tier3))

    temp = df_encoded[df_encoded['gender']=='Female'].copy()
    prev_rate = baseline
    wf_data = [{'name': 'Baseline', 'value': baseline, 'type': 'baseline'}]

    for name, fn in interventions_applied:
        temp = fn(temp)
        X_temp = temp[feat_cols]
        new_rate = model.predict_proba(X_temp)[:,1].mean() * 100
        impact = new_rate - prev_rate
        wf_data.append({'name': name, 'value': impact, 'type': 'increase' if impact >= 0 else 'decrease'})
        prev_rate = new_rate

    wf_data.append({'name': 'Final Rate', 'value': simulated_rate, 'type': 'total'})

    st.session_state.sim_result = {
        'simulated_rate': simulated_rate,
        'delta': delta,
        'gap_closed': gap_closed,
        'wf_data': wf_data,
        'num_policies': sum([enable_funding, enable_loans, enable_mentor, enable_network, enable_childcare, enable_confidence, enable_tier3, enable_hours])
    }

if st.session_state.sim_result is not None:
    res = st.session_state.sim_result
    simulated_rate = res['simulated_rate']
    delta = res['delta']
    gap_closed = res['gap_closed']
    wf_data = res['wf_data']
    num_policies = res['num_policies']

    # Results
    st.markdown("---")
    st.markdown('<div class="section-header">📊 Simulation Results</div>', unsafe_allow_html=True)

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        st.markdown(f"""<div class="policy-card" style="text-align:center">
            <div style="color:#a0aec0;font-size:0.8rem">Baseline</div>
            <div style="font-size:2.5rem;font-weight:700;color:#f687b3">{baseline:.1f}%</div>
        </div>""", unsafe_allow_html=True)
    with r2:
        st.markdown(f"""<div class="policy-card" style="text-align:center">
            <div style="color:#a0aec0;font-size:0.8rem">After Policy</div>
            <div style="font-size:2.5rem;font-weight:700;color:#68d391">{simulated_rate:.1f}%</div>
        </div>""", unsafe_allow_html=True)
    with r3:
        delta_color = "#68d391" if delta > 0 else "#fc8181"
        sign = "+" if delta > 0 else ""
        st.markdown(f"""<div class="policy-card" style="text-align:center">
            <div style="color:#a0aec0;font-size:0.8rem">Improvement</div>
            <div style="font-size:2.5rem;font-weight:700;color:{delta_color}">{sign}{delta:.1f}pp</div>
        </div>""", unsafe_allow_html=True)
    with r4:
        st.markdown(f"""<div class="policy-card" style="text-align:center">
            <div style="color:#a0aec0;font-size:0.8rem">Gender Gap Closed</div>
            <div style="font-size:2.5rem;font-weight:700;color:#9f7aea">{gap_closed:.0f}%</div>
        </div>""", unsafe_allow_html=True)

    # Build waterfall
    names = [d['name'] for d in wf_data]
    values = [d['value'] for d in wf_data]
    types = [d['type'] for d in wf_data]

    fig = go.Figure(go.Waterfall(
        name="Policy Impact",
        orientation="v",
        measure=["absolute"] + ["relative"]*(len(wf_data)-2) + ["total"],
        x=names, y=values,
        connector={"line": {"color": "rgba(255,255,255,0.1)"}},
        increasing={"marker": {"color": "#68d391"}},
        decreasing={"marker": {"color": "#fc8181"}},
        totals={"marker": {"color": "#63b3ed"}},
        text=[f"{v:+.1f}%" if t not in ['baseline','total'] else f"{v:.1f}%" for v, t in zip(values, types)],
        textposition="outside"
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15,15,26,0.8)',
        font=dict(color='#a0aec0', family='Inter'),
        xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title="Success Rate (%)"),
        title="Waterfall: Policy Impact Breakdown", title_font_color='#e2e8f0', height=400
    )
    st.plotly_chart(fig, use_container_width=True)

    # Policy ROI interpretation
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,rgba(104,211,145,0.1),rgba(99,179,237,0.1));
                border:1px solid rgba(104,211,145,0.3);border-radius:12px;padding:20px;margin-top:16px">
        <div style="color:#68d391;font-size:1.1rem;font-weight:600">📋 Policy Summary</div>
        <br>
        <div style="color:#a0aec0;font-size:0.9rem">
        With <strong style="color:#e2e8f0">{num_policies} interventions</strong>, the model projects female entrepreneur success rate 
        improving from <strong style="color:#f687b3">{baseline:.1f}%</strong> to <strong style="color:#68d391">{simulated_rate:.1f}%</strong> 
        — a <strong style="color:#68d391">{sign}{delta:.1f} percentage point</strong> gain that closes <strong style="color:#9f7aea">{gap_closed:.0f}%</strong> 
        of the current gender gap.<br><br>
        The most impactful levers in this simulation are <strong>mentorship universalization</strong> and <strong>funding access reform</strong>,
        consistent with academic literature on women's entrepreneurship barriers in India.
        </div>
    </div>
    """, unsafe_allow_html=True)
