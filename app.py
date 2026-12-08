import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Bot Account Detection & Risk Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM PROFESSIONAL CSS (NO EMOJIS / CLEAN ENTERPRISE THEME) ---
st.markdown("""
    <style>
    /* Main background and typography */
    .stApp {
        background-color: #f8fafc;
        color: #1e293b;
        font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Header Banner */
    .main-header {
        background-color: #0f172a;
        padding: 1.5rem 2rem;
        border-radius: 8px;
        margin-bottom: 1.5rem;
        border-left: 5px solid #2563eb;
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 1.75rem;
        font-weight: 600;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .main-header p {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0.35rem 0 0 0;
    }

    /* Metric Cards */
    div[data-testid="metric-container"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 1rem 1.25rem;
        border-radius: 8px;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
    }
    div[data-testid="metric-container"] label {
        color: #64748b;
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #0f172a;
        font-size: 1.7rem;
        font-weight: 700;
    }

    /* Section Containers */
    .section-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: #0f172a;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 0.4rem;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    
    /* Clean Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #cbd5e1;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #f1f5f9;
        border-radius: 6px 6px 0 0;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        color: #475569;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ffffff;
        color: #1d4ed8;
        border-top: 3px solid #1d4ed8;
    }
    </style>
""", unsafe_allow_html=True)

# --- LOAD DATA & ARTIFACTS ---
@st.cache_data
def load_data():
    df = pd.read_csv('data/scored_accounts.csv')
    df['Created At'] = pd.to_datetime(df['Created At'])
    df['Account Type'] = df['Bot Label'].map({0: 'Genuine User', 1: 'Bot Account'})
    df['Verification Status'] = df['Verified'].map({0: 'Unverified', 1: 'Verified'})
    return df

@st.cache_resource
def load_model():
    model = joblib.load('models/bot_classifier.pkl')
    scaler = joblib.load('models/scaler.pkl')
    return model, scaler

df = load_data()
model, scaler = load_model()

# --- SIDEBAR FILTERS ---
st.sidebar.markdown("### Control Panel")
st.sidebar.markdown("Filter accounts across all dashboard views.")

selected_risk = st.sidebar.multiselect(
    "Risk Classification",
    options=["High Risk", "Medium Risk", "Low Risk"],
    default=["High Risk", "Medium Risk", "Low Risk"]
)

selected_verified = st.sidebar.selectbox(
    "Verification Filter",
    options=["All Accounts", "Verified Only", "Unverified Only"]
)

min_followers, max_followers = st.sidebar.slider(
    "Follower Count Range",
    min_value=int(df['Follower Count'].min()),
    max_value=int(df['Follower Count'].max()),
    value=(int(df['Follower Count'].min()), int(df['Follower Count'].max()))
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Model Specifications**")
st.sidebar.caption("Classifier: Random Forest (Depth 12)")
st.sidebar.caption("Balancing: SMOTE Oversampling")
st.sidebar.caption("Graph Engine: NetworkX Shared-Hashtag")

# Apply Sidebar Filters
filtered_df = df[
    (df['risk_level'].isin(selected_risk)) &
    (df['Follower Count'] >= min_followers) &
    (df['Follower Count'] <= max_followers)
]

if selected_verified == "Verified Only":
    filtered_df = filtered_df[filtered_df['Verified'] == 1]
elif selected_verified == "Unverified Only":
    filtered_df = filtered_df[filtered_df['Verified'] == 0]

# --- HEADER BANNER ---
st.markdown("""
    <div class="main-header">
        <h1>Social Platform Bot Detection and Risk Intelligence</h1>
        <p>Behavioral, Temporal, NLP, and Network-Based Automated Account Monitoring System</p>
    </div>
""", unsafe_allow_html=True)

# --- TOP KPI METRIC ROW ---
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

total_accts = len(filtered_df)
high_risk_accts = (filtered_df['risk_level'] == 'High Risk').sum()
high_risk_pct = (high_risk_accts / total_accts * 100) if total_accts > 0 else 0
avg_risk = filtered_df['risk_score'].mean() if total_accts > 0 else 0
network_linked = (filtered_df['network_degree'] > 0).sum()
night_posters = (filtered_df['is_night_post'] == 1).sum()

kpi1.metric("Monitored Accounts", f"{total_accts:,}")
kpi2.metric("High-Risk Flagged", f"{high_risk_accts:,}", f"{high_risk_pct:.1f}% of selection", delta_color="inverse")
kpi3.metric("Mean Risk Score", f"{avg_risk:.1f} / 100")
kpi4.metric("Network-Clustered", f"{network_linked:,}")
kpi5.metric("Late-Night Activity", f"{night_posters:,}")

st.markdown("<br>", unsafe_allow_html=True)

# --- NAVIGATION TABS ---
tab1, tab2, tab3, tab4 = st.tabs([
    "Executive Analytics",
    "Account Risk Explorer",
    "Coordinated Group Analysis",
    "Single Account Risk Evaluator"
])

# ==========================================
# TAB 1: EXECUTIVE ANALYTICS & VISUALIZATIONS
# ==========================================
with tab1:
    st.markdown('<div class="section-title">Risk Distribution and Behavioral Patterns</div>', unsafe_allow_html=True)
    
    col_left, col_right = st.columns(2)
    
    with col_left:
        # Chart 1: Risk Score Histogram
        fig_hist = px.histogram(
            filtered_df,
            x="risk_score",
            color="risk_level",
            nbins=30,
            title="Account Risk Score Distribution (0 - 100 Scale)",
            labels={"risk_score": "Bot Risk Score", "count": "Account Count", "risk_level": "Risk Tier"},
            color_discrete_map={
                "High Risk": "#dc2626",
                "Medium Risk": "#d97706",
                "Low Risk": "#2563eb"
            }
        )
        fig_hist.update_layout(
            plot_bgcolor="#ffffff",
            paper_bgcolor="#ffffff",
            margin=dict(l=20, r=20, t=45, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
        # Chart 2: Hourly Posting Pattern
        hourly_data = filtered_df.groupby(['post_hour', 'Account Type']).size().reset_index(name='Posts')
        fig_hour = px.line(
            hourly_data,
            x="post_hour",
            y="Posts",
            color="Account Type",
            markers=True,
            title="24-Hour Posting Cadence (Genuine vs. Automated)",
            labels={"post_hour": "Hour of Day (0 - 23)", "Posts": "Post Volume"},
            color_discrete_map={
                "Bot Account": "#dc2626",
                "Genuine User": "#1e40af"
            }
        )
        fig_hour.add_vrect(x0=0, x1=5, fillcolor="#94a3b8", opacity=0.15, line_width=0, annotation_text="Odd-Hour Window")
        fig_hour.update_layout(
            plot_bgcolor="#ffffff",
            paper_bgcolor="#ffffff",
            xaxis=dict(tickmode='linear', dtick=2),
            margin=dict(l=20, r=20, t=45, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_hour, use_container_width=True)

    col_bottom_left, col_bottom_right = st.columns(2)

    with col_bottom_left:
        # Chart 3: Follower vs Retweet Scatter (Sampled for crisp performance)
        sample_scatter = filtered_df.sample(min(2500, len(filtered_df)), random_state=42)
        fig_scatter = px.scatter(
            sample_scatter,
            x="Follower Count",
            y="Retweet Count",
            color="risk_level",
            opacity=0.65,
            title="Engagement Anomaly: Follower Count vs. Retweet Volume",
            labels={"Follower Count": "Follower Count", "Retweet Count": "Retweet Count", "risk_level": "Risk Tier"},
            color_discrete_map={
                "High Risk": "#dc2626",
                "Medium Risk": "#d97706",
                "Low Risk": "#2563eb"
            }
        )
        fig_scatter.update_layout(
            plot_bgcolor="#ffffff",
            paper_bgcolor="#ffffff",
            margin=dict(l=20, r=20, t=45, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col_bottom_right:
        # Chart 4: Model Feature Importance
        feature_names = [
            'Retweet Count', 'Mention Count', 'Follower Count', 'Verified',
            'Account Age (Days)', 'Posting Hour', 'Late-Night Flag',
            'Username Digits', 'Username Length', 'Total Engagement',
            'Engagement / Follower', 'Hashtag Count', 'Tweet Length',
            'Word Count', 'TF-IDF Mean', 'Shared Location Count', 'Network Degree'
        ]
        importances = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model.feature_importances_
        }).sort_values(by='Importance', ascending=True).tail(10)

        fig_imp = px.bar(
            importances,
            x="Importance",
            y="Feature",
            orientation='h',
            title="Top 10 Predictive Signals Driving Risk Scores",
            color_discrete_sequence=["#1e3a8a"]
        )
        fig_imp.update_layout(
            plot_bgcolor="#ffffff",
            paper_bgcolor="#ffffff",
            margin=dict(l=20, r=20, t=45, b=20)
        )
        st.plotly_chart(fig_imp, use_container_width=True)

# ==========================================
# TAB 2: ACCOUNT RISK EXPLORER
# ==========================================
with tab2:
    st.markdown('<div class="section-title">Account-Level Risk Audit and Interpretable Indicators</div>', unsafe_allow_html=True)
    
    search_col1, search_col2 = st.columns([2, 1])
    search_user = search_col1.text_input("Search by Username or User ID", placeholder="Enter username or numeric ID...")
    sort_order = search_col2.selectbox("Sort Records By", ["Highest Risk Score", "Lowest Risk Score", "Highest Retweet Count"])

    table_df = filtered_df.copy()
    if search_user.strip():
        table_df = table_df[
            table_df['Username'].str.contains(search_user, case=False, na=False) |
            table_df['User ID'].astype(str).str.contains(search_user, na=False)
        ]

    if sort_order == "Highest Risk Score":
        table_df = table_df.sort_values(by="risk_score", ascending=False)
    elif sort_order == "Lowest Risk Score":
        table_df = table_df.sort_values(by="risk_score", ascending=True)
    else:
        table_df = table_df.sort_values(by="Retweet Count", ascending=False)

    display_cols = [
        'User ID', 'Username', 'risk_score', 'risk_level',
        'Follower Count', 'Retweet Count', 'Verification Status',
        'Location', 'indicators'
    ]
    
    st.dataframe(
        table_df[display_cols].head(250),
        use_container_width=True,
        height=460,
        column_config={
            "risk_score": st.column_config.ProgressColumn(
                "Risk Score",
                format="%.1f",
                min_value=0,
                max_value=100,
            ),
            "risk_level": "Risk Tier",
            "indicators": "Detected Behavioral Indicators"
        }
    )

    csv_export = table_df[display_cols].head(1000).to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Export Filtered Audit Report (CSV)",
        data=csv_export,
        file_name="bot_risk_audit_report.csv",
        mime="text/csv"
    )

# ==========================================
# TAB 3: COORDINATED GROUP ANALYSIS
# ==========================================
with tab3:
    st.markdown('<div class="section-title">Network Clusters and Coordinated Campaign Detection</div>', unsafe_allow_html=True)
    
    grp_col1, grp_col2 = st.columns(2)
    
    with grp_col1:
        # Top Locations with High Risk Accounts
        loc_risk = (
            filtered_df[filtered_df['risk_level'] == 'High Risk']['Location']
            .value_counts()
            .head(12)
            .reset_index()
        )
        loc_risk.columns = ['Location', 'High-Risk Accounts']
        
        fig_loc = px.bar(
            loc_risk,
            x='High-Risk Accounts',
            y='Location',
            orientation='h',
            title="Top Geographic Hubs for High-Risk Accounts",
            color_discrete_sequence=["#b91c1c"]
        )
        fig_loc.update_layout(
            yaxis={'categoryorder': 'total ascending'},
            plot_bgcolor="#ffffff",
            paper_bgcolor="#ffffff",
            margin=dict(l=20, r=20, t=45, b=20)
        )
        st.plotly_chart(fig_loc, use_container_width=True)

    with grp_col2:
        # Coordinated Hashtag Clusters
        tag_df = filtered_df[filtered_df['Hashtags'].notna() & (filtered_df['Hashtags'] != '')].copy()
        tag_df['post_date'] = tag_df['Created At'].dt.date
        coord_summary = (
            tag_df.groupby(['Hashtags', 'post_date'])
            .agg(
                Accounts=('User ID', 'count'),
                Avg_Risk=('risk_score', 'mean')
            )
            .reset_index()
            .sort_values(by=['Accounts', 'Avg_Risk'], ascending=False)
            .head(15)
        )
        coord_summary['Avg_Risk'] = coord_summary['Avg_Risk'].round(1)
        st.markdown("**Top Coordinated Hashtag Clusters (Same-Day Burst Activity)**")
        st.dataframe(coord_summary, use_container_width=True, height=370)

# ==========================================
# TAB 4: SINGLE ACCOUNT RISK EVALUATOR
# ==========================================
with tab4:
    st.markdown('<div class="section-title">Real-Time Account Risk Scoring Simulator</div>', unsafe_allow_html=True)
    st.write("Adjust profile and activity parameters below to evaluate automated behavior probability in real time.")
    
    sim_col1, sim_col2, sim_col3 = st.columns(3)
    
    with sim_col1:
        sim_username = st.text_input("Account Username", value="news_alert8842")
        sim_verified = st.selectbox("Verification Status", options=["Unverified", "Verified"])
        sim_age = st.number_input("Account Age (Days)", min_value=1, max_value=5000, value=180)
        
    with sim_col2:
        sim_followers = st.number_input("Follower Count", min_value=0, max_value=100000, value=420)
        sim_retweets = st.number_input("Average Retweet Count", min_value=0, max_value=1000, value=78)
        sim_mentions = st.number_input("Average Mention Count", min_value=0, max_value=100, value=4)
        
    with sim_col3:
        sim_hour = st.slider("Primary Posting Hour (0 = Midnight, 23 = 11 PM)", 0, 23, 2)
        sim_hashtags = st.slider("Hashtags per Post", 0, 10, 3)
        sim_degree = st.slider("Shared-Hashtag Network Connections", 0, 50, 4)

    if st.button("Run Risk Evaluation", type="primary"):
        u_digits = sum(c.isdigit() for c in sim_username)
        u_len = len(sim_username)
        ver_int = 1 if sim_verified == "Verified" else 0
        is_night = 1 if (0 <= sim_hour <= 5) else 0
        eng_total = sim_retweets + sim_mentions
        eng_ratio = eng_total / (sim_followers + 1)

        input_row = pd.DataFrame([{
            'Retweet Count': sim_retweets,
            'Mention Count': sim_mentions,
            'Follower Count': sim_followers,
            'Verified': ver_int,
            'account_age_days': sim_age,
            'post_hour': sim_hour,
            'is_night_post': is_night,
            'username_digits': u_digits,
            'username_length': u_len,
            'engagement_total': eng_total,
            'engagement_per_follower': eng_ratio,
            'hashtag_count': sim_hashtags,
            'tweet_length': 72,
            'word_count': 11,
            'tfidf_mean': 0.05,
            'shared_location_count': 2,
            'network_degree': sim_degree
        }])

        prob = model.predict_proba(scaler.transform(input_row))[0][1]
        risk_val = round(prob * 100, 1)

        res_col1, res_col2 = st.columns([1, 2])
        
        with res_col1:
            gauge_color = "#dc2626" if risk_val >= 70 else ("#d97706" if risk_val >= 40 else "#2563eb")
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_val,
                title={'text': "Calculated Bot Risk Score"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': gauge_color},
                    'steps': [
                        {'range': [0, 40], 'color': "#eff6ff"},
                        {'range': [40, 70], 'color': "#fffbeb"},
                        {'range': [70, 100], 'color': "#fef2f2"}
                    ]
                }
            ))
            fig_gauge.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=10), paper_bgcolor="#ffffff")
            st.plotly_chart(fig_gauge, use_container_width=True)

        with res_col2:
            tier = "HIGH RISK" if risk_val >= 70 else ("MEDIUM RISK" if risk_val >= 40 else "LOW RISK")
            st.markdown(f"#### Classification Result: {tier}")
            
            flags = []
            if u_digits >= 2:
                flags.append("Username contains multiple numeric characters")
            if is_night == 1:
                flags.append("Activity concentrated in late-night window (12:00 AM - 5:00 AM)")
            if eng_ratio > 0.05:
                flags.append("Disproportionately high retweet-to-follower ratio")
            if sim_degree > 0:
                flags.append("Account linked to shared-hashtag network cluster")
            if ver_int == 0 and sim_followers < 500:
                flags.append("Unverified profile with low organic follower base")

            st.markdown("**Interpretable Diagnostic Indicators:**")
            if flags:
                for f in flags:
                    st.markdown(f"- {f}")
            else:
                st.markdown("- Activity metrics align with normal human baseline behavior.")