import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Bot Account Detection Monitor", layout="wide")

# Load data and model
@st.cache_data
def load_data():
    return pd.read_csv('data/scored_accounts.csv')

df = load_data()
model = joblib.load('models/bot_classifier.pkl')
scaler = joblib.load('models/scaler.pkl')

st.title("Social Media Bot Account Detection & Risk Dashboard")

# --- Top KPI Metrics ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Accounts Analyzed", f"{len(df):,}")
col2.metric("High-Risk Accounts", f"{(df['risk_level'] == 'High Risk').sum():,}")
col3.metric("Average Risk Score", f"{df['risk_score'].mean():.1f} / 100")
col4.metric("Network-Linked Accounts", f"{(df['network_degree'] > 0).sum():,}")

st.divider()

# --- Tabs for Monitoring ---
tab1, tab2, tab3 = st.tabs(["Account Risk Explorer", "Check Single Account", "Coordinated Groups"])

with tab1:
    st.subheader("Filter & Inspect Flagged Accounts")
    risk_filter = st.selectbox("Select Risk Level", ["All", "High Risk", "Medium Risk", "Low Risk"])
    filtered_df = df if risk_filter == "All" else df[df['risk_level'] == risk_filter]
    
    st.dataframe(
        filtered_df[['User ID', 'Username', 'risk_score', 'risk_level', 'Follower Count', 'Retweet Count', 'indicators']].head(100),
        use_container_width=True
    )

with tab2:
    st.subheader("Live Account Risk Simulator")
    c1, c2, c3 = st.columns(3)
    username = c1.text_input("Username", "user9921")
    followers = c2.number_input("Follower Count", min_value=0, value=150)
    retweets = c3.number_input("Retweet Count", min_value=0, value=85)
    
    mentions = c1.number_input("Mention Count", min_value=0, value=4)
    verified = c2.selectbox("Verified Account?", [0, 1])
    post_hour = c3.slider("Posting Hour (0-23)", 0, 23, 3)

    if st.button("Calculate Bot Risk Score"):
        u_digits = sum(c.isdigit() for c in username)
        is_night = 1 if (0 <= post_hour <= 5) else 0
        eng_total = retweets + mentions
        eng_ratio = eng_total / (followers + 1)
        
        sample = pd.DataFrame([{
            'Retweet Count': retweets, 'Mention Count': mentions,
            'Follower Count': followers, 'Verified': verified,
            'account_age_days': 300, 'post_hour': post_hour,
            'is_night_post': is_night, 'username_digits': u_digits,
            'username_length': len(username), 'engagement_total': eng_total,
            'engagement_per_follower': eng_ratio, 'hashtag_count': 2,
            'tweet_length': 75, 'word_count': 12, 'tfidf_mean': 0.05,
            'shared_location_count': 1, 'network_degree': 0
        }])
        
        prob = model.predict_proba(scaler.transform(sample))[0][1]
        score = round(prob * 100, 1)
        st.metric("Predicted Bot Risk Score", f"{score} / 100")

with tab3:
    st.subheader("Coordinated Hashtag & Location Activity")
    top_locations = df[df['risk_level'] == 'High Risk']['Location'].value_counts().head(10)
    st.bar_chart(top_locations)