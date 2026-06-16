import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="Success Predictor · Entrepreneur", page_icon="🤖", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .main { background: #0f0f1a; }
    [data-testid="stSidebar"] { background: #0f0f1a !important; border-right: 1px solid rgba(255,255,255,0.07); }
    .section-header { font-size: 1.2rem; font-weight: 600; color: #e2e8f0; border-left: 4px solid #9f7aea; padding-left: 12px; margin: 28px 0 14px; }
    .page-title { font-size: 2rem; font-weight: 700; color: #e2e8f0; margin-bottom: 4px; }
    .page-sub { color: #6b7280; font-size: 0.9rem; margin-bottom: 20px; }
    .model-badge { display: inline-block; background: rgba(159,122,234,0.15); border: 1px solid rgba(159,122,234,0.4); color: #9f7aea; border-radius: 20px; padding: 3px 14px; font-size: 0.78rem; font-weight: 600; }
    .pred-card { border-radius: 16px; padding: 30px; text-align: center; margin: 12px 0; }
    .pred-high { background: linear-gradient(135deg,rgba(104,211,145,0.12),rgba(104,211,145,0.03)); border: 2px solid rgba(104,211,145,0.45); }
    .pred-low  { background: linear-gradient(135deg,rgba(252,129,74,0.12),rgba(252,129,74,0.03));  border: 2px solid rgba(252,129,74,0.45); }
    .pred-pct  { font-size: 4rem; font-weight: 700; line-height: 1; }
    .pred-label { color: #6b7280; font-size: 0.9rem; margin-top: 8px; }
    .rec-card { background: linear-gradient(135deg,rgba(159,122,234,0.08),rgba(99,179,237,0.08)); border: 1px solid rgba(159,122,234,0.25); border-radius: 12px; padding: 16px; margin: 8px 0; }
    .rec-icon { font-size: 1.4rem; }
    .rec-title { color: #e2e8f0; font-weight: 600; margin: 8px 0 4px; font-size: 0.95rem; }
    .rec-desc  { color: #718096; font-size: 0.82rem; line-height: 1.55; }
    .input-section { background: #161b22; border: 1px solid rgba(255,255,255,0.06); border-radius: 14px; padding: 20px 24px; margin-bottom: 16px; }
    .input-section-title { color: #9f7aea; font-weight: 600; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 14px; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("data/gender_inequality_india.csv")

@st.cache_resource
def train_model():
    df = pd.read_csv("data/gender_inequality_india.csv")
    les = {}
    for col, name in [('gender','gender'),('business_sector','sector'),('education_level','edu'),('city_tier','tier'),('product_or_service','ps')]:
        les[name] = LabelEncoder()
        df[f'{name}_enc'] = les[name].fit_transform(df[col])

    features = ['gender_enc','funding_raised_inr','has_mentor','network_size_linkedin',
                'prior_work_exp_years','working_hours_per_week','age_at_business_start',
                'num_cofounders','marketing_spend_pct','primary_caregiver','career_break_taken',
                'self_doubt_score','loan_rejection_count','industry_exp_years','team_size_at_start',
                'sector_enc','edu_enc','tier_enc','ps_enc']
    X = df[features]; y = df['business_success']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Train validation model to get AUC
    val_model = GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.08, random_state=42)
    val_model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, val_model.predict_proba(X_test)[:,1])
    
    # Train final model on entire dataset for maximum accuracy
    model = GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.08, random_state=42)
    model.fit(X, y)
    
    return model, les, features, auc

df = load_data()
model, les, features, auc = train_model()

st.markdown('<div class="page-title">🤖 Business Success Predictor</div>', unsafe_allow_html=True)
st.markdown(f'<div class="page-sub">AI-powered prediction using Gradient Boosting &nbsp;·&nbsp; <span class="model-badge">AUC Score: {auc:.3f}</span> &nbsp;·&nbsp; Fill in your venture profile below</div>', unsafe_allow_html=True)

# ── Input form ─────────────────────────────────────────────────────────────────
with st.container():
    st.markdown('<div class="input-section"><div class="input-section-title">🏢 Business Profile</div>', unsafe_allow_html=True)
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        gender   = st.selectbox("Your Gender", ["Female", "Male"])
        sector   = st.selectbox("Business Sector", sorted(df['business_sector'].unique()))
        edu      = st.selectbox("Education Level", df['education_level'].unique())
    with r1c2:
        city_tier = st.selectbox("City Tier", ["Tier 1", "Tier 2", "Tier 3"])
        prod_svc  = st.selectbox("Business Type", df['product_or_service'].unique())
        funding   = st.number_input("Funding Raised (INR)", min_value=0, max_value=5000000, value=150000, step=10000)
    with r1c3:
        age       = st.slider("Age When You Started", 18, 60, 28)
        exp       = st.slider("Prior Work Experience (years)", 0.0, 20.0, 3.0, 0.5)
        ind_exp   = st.slider("Industry-Specific Experience (years)", 0.0, 20.0, 2.0, 0.5)
    st.markdown('</div>', unsafe_allow_html=True)

with st.container():
    st.markdown('<div class="input-section"><div class="input-section-title">👥 Team & Operations</div>', unsafe_allow_html=True)
    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        network    = st.slider("LinkedIn Connections", 0, 1000, 150)
        cofounders = st.slider("Number of Co-founders", 0, 5, 1)
        team_size  = st.slider("Team Size at Start", 1, 15, 3)
    with r2c2:
        work_hrs   = st.slider("Working Hours per Week", 20, 80, 48)
        mktg_pct   = st.slider("Marketing Budget (%)", 0.0, 50.0, 10.0, 0.5)
        self_doubt = st.slider("Self-Doubt Level (1 = low, 5 = high)", 1, 5, 2)
    with r2c3:
        loan_rej   = st.slider("Number of Loan Rejections Faced", 0, 5, 1)
        has_mentor = st.toggle("Has a Business Mentor", value=False)
        caregiver  = st.toggle("Primary Caregiver at Home", value=False)
        career_brk = st.toggle("Took a Career Break", value=False)
    st.markdown('</div>', unsafe_allow_html=True)

# Initialize session state for prediction
if 'predictor_result' not in st.session_state:
    st.session_state.predictor_result = None

if st.button("🔮 Predict My Success Probability", type="primary", use_container_width=True):
    inp = {
        'gender_enc':            les['gender'].transform([gender])[0],
        'funding_raised_inr':    funding,
        'has_mentor':            int(has_mentor),
        'network_size_linkedin': network,
        'prior_work_exp_years':  exp,
        'working_hours_per_week':work_hrs,
        'age_at_business_start': age,
        'num_cofounders':        cofounders,
        'marketing_spend_pct':   mktg_pct,
        'primary_caregiver':     int(caregiver),
        'career_break_taken':    int(career_brk),
        'self_doubt_score':      self_doubt,
        'loan_rejection_count':  loan_rej,
        'industry_exp_years':    ind_exp,
        'team_size_at_start':    team_size,
        'sector_enc':            les['sector'].transform([sector])[0],
        'edu_enc':               les['edu'].transform([edu])[0],
        'tier_enc':              les['tier'].transform([city_tier])[0],
        'ps_enc':                les['ps'].transform([prod_svc])[0],
    }
    X_inp = pd.DataFrame([inp])[features]
    prob = model.predict_proba(X_inp)[0][1]
    pct  = prob * 100

    st.session_state.predictor_result = {
        'pct': pct,
        'has_mentor': has_mentor,
        'network': network,
        'funding': funding,
        'loan_rej': loan_rej,
        'self_doubt': self_doubt,
        'caregiver': caregiver,
        'gender': gender
    }

if st.session_state.predictor_result is not None:
    res = st.session_state.predictor_result
    pct = res['pct']
    has_mentor = res['has_mentor']
    network = res['network']
    funding = res['funding']
    loan_rej = res['loan_rej']
    self_doubt = res['self_doubt']
    caregiver = res['caregiver']
    res_gender = res['gender']

    st.markdown("---")
    st.markdown('<div class="section-header">Your Prediction</div>', unsafe_allow_html=True)

    cp, cg = st.columns([1, 2])
    with cp:
        cls   = "pred-high" if pct >= 50 else "pred-low"
        color = "#68d391"   if pct >= 50 else "#fc8181"
        verdict = "HIGH CHANCE OF SUCCESS ✅" if pct >= 50 else "NEEDS ATTENTION ⚠️"
        st.markdown(f"""
        <div class="pred-card {cls}">
            <div class="pred-pct" style="color:{color}">{pct:.1f}%</div>
            <div class="pred-label">Predicted Success Probability</div>
            <br>
            <div style="font-weight:600;color:{color};font-size:0.95rem">{verdict}</div>
            <div style="color:#4a5568;font-size:0.75rem;margin-top:8px">
                Female avg: 38% &nbsp;|&nbsp; Male avg: 58%
            </div>
        </div>
        """, unsafe_allow_html=True)

    with cg:
        ref_success = 38 if res_gender == "Female" else 58
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=pct,
            domain={'x':[0,1],'y':[0,1]},
            title={'text':"Success Probability",'font':{'color':'#e2e8f0','size':15}},
            delta={'reference':ref_success,'increasing':{'color':'#68d391'},'decreasing':{'color':'#fc8181'}},
            number={'suffix':'%','font':{'color':color,'size':40}},
            gauge={
                'axis':{'range':[0,100],'tickcolor':'#4a5568','tickfont':{'color':'#6b7280'}},
                'bar':{'color':color,'thickness':0.25},
                'bgcolor':'rgba(22,27,34,0.9)',
                'bordercolor':'rgba(255,255,255,0.08)',
                'steps':[
                    {'range':[0,40],'color':'rgba(252,129,74,0.1)'},
                    {'range':[40,60],'color':'rgba(246,173,85,0.1)'},
                    {'range':[60,100],'color':'rgba(104,211,145,0.1)'}
                ],
                'threshold':{'line':{'color':'white','width':2},'thickness':0.8,'value':50}
            }
        ))
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color':'#a0aec0'}, height=280, margin=dict(t=40,b=20))
        st.plotly_chart(fig, use_container_width=True)

    # Feature importance
    st.markdown('<div class="section-header">What Drives Business Success (Top Factors)</div>', unsafe_allow_html=True)
    imp = model.feature_importances_
    labels = ['Gender','Funding Raised','Has Mentor','LinkedIn Network','Work Experience',
              'Working Hours/Week','Age at Start','Co-founders','Marketing Budget',
              'Caregiver Burden','Career Break','Self-Doubt Level','Loan Rejections',
              'Industry Experience','Team Size','Sector','Education','City Tier','Business Type']
    top = np.argsort(imp)[::-1][:10]
    palette = ['#63b3ed','#9f7aea','#68d391','#f687b3','#f6ad55','#63b3ed','#9f7aea','#68d391','#f687b3','#f6ad55']
    fig2 = go.Figure(go.Bar(
        x=imp[top], y=[labels[i] for i in top], orientation='h',
        marker_color=palette, text=[f"{imp[i]*100:.1f}%" for i in top], textposition='outside'
    ))
    fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,17,23,0.9)',
                       font=dict(color='#a0aec0',family='Inter'), height=340,
                       xaxis=dict(gridcolor='rgba(255,255,255,0.04)', title="Importance Score"),
                       yaxis=dict(gridcolor='rgba(255,255,255,0.04)'),
                       title="Top 10 Factors That Predict Business Success",
                       title_font=dict(color='#e2e8f0',size=14),
                       margin=dict(l=10,r=70,t=40,b=10))
    st.plotly_chart(fig2, use_container_width=True)

    # Personalized recommendations
    st.markdown('<div class="section-header">Your Personalized Action Plan</div>', unsafe_allow_html=True)
    recs = []
    if not has_mentor:
        recs.append(("🎯","Get a Mentor","Mentored founders in this dataset are nearly twice as likely to succeed. Seek sector-specific mentors via iSPIRT, TiE, or NASSCOM."))
    if network < 200:
        recs.append(("🤝","Grow Your Network","Founders with 200+ connections see better funding and partnership outcomes. Attend industry meetups and founder summits."))
    if funding < 100000:
        recs.append(("💰","Raise More Capital","Low initial capital is the #1 killer for early-stage ventures. Explore SIDBI Women schemes, MUDRA loans, and angel networks."))
    if loan_rej > 1:
        recs.append(("🏦","Fix Loan Access","Multiple rejections signal a credit or collateral gap. CGTMSE guarantee schemes are designed specifically for this situation."))
    if self_doubt > 3:
        recs.append(("💪","Work on Confidence","High self-doubt correlates directly with poor outcomes. Join communities like FICCI FLO or WEConnect India to build confidence."))
    if caregiver:
        recs.append(("🏠","Manage the Dual Role","As a primary caregiver, outsource non-core tasks and explore co-working spaces with childcare support to protect your work hours."))
    if not recs:
        recs.append(("⭐","You're Well-Positioned","Your profile is strong. Focus on execution — your fundamentals put you well above the average for your cohort."))

    cols = st.columns(min(len(recs), 3))
    for i, (icon, title, desc) in enumerate(recs[:3]):
        with cols[i]:
            st.markdown(f'<div class="rec-card"><div class="rec-icon">{icon}</div><div class="rec-title">{title}</div><div class="rec-desc">{desc}</div></div>', unsafe_allow_html=True)
    if len(recs) > 3:
        cols2 = st.columns(min(len(recs)-3, 3))
        for i, (icon, title, desc) in enumerate(recs[3:6]):
            with cols2[i]:
                st.markdown(f'<div class="rec-card"><div class="rec-icon">{icon}</div><div class="rec-title">{title}</div><div class="rec-desc">{desc}</div></div>', unsafe_allow_html=True)
