# =========================================================
# FILE NAME : app.py
# =========================================================

import streamlit as st
import pandas as pd
import pickle

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------

st.set_page_config(
    page_title="InstaVision",
    page_icon="📈",
    layout="wide"
)

# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------

@st.cache_resource
def load_model():

    with open("instavision_model.pkl", "rb") as f:
        model = pickle.load(f)

    return model

model = load_model()

# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

df = pd.read_csv("Instagram_Analytics.csv")

# ---------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------

st.markdown("""
<style>

/* BACKGROUND */

.stApp {
    background: linear-gradient(
        135deg,
        #7b2ff7 0%,
        #f107a3 50%,
        #ff6a00 100%
    );

    background-attachment: fixed;
}

/* REMOVE HEADER */

header {
    background: transparent !important;
}

/* TITLE */

.main-title {

    text-align: center;

    font-size: 80px;

    font-weight: 800;

    color: white;

    margin-bottom: 10px;
}

/* SUBTITLE */

.subtitle {

    text-align: center;

    font-size: 28px;

    color: white;

    margin-bottom: 40px;
}

/* GLASS CARD */

.glass {

    background: rgba(255,255,255,0.15);

    backdrop-filter: blur(12px);

    border-radius: 25px;

    padding: 30px;

    margin-bottom: 20px;

    box-shadow: 0px 8px 30px rgba(0,0,0,0.3);
}

/* LABELS */

label {

    color: white !important;

    font-weight: 700 !important;
}

/* SELECT BOX */

.stSelectbox div[data-baseweb="select"] {

    background: rgba(255,255,255,0.95);

    border-radius: 15px;
}

/* NUMBER INPUT */

.stNumberInput input {

    background: rgba(255,255,255,0.95);

    border-radius: 15px;
}

/* BUTTON */

div.stButton > button {

    width: 100%;

    height: 75px;

    border-radius: 20px;

    border: none;

    background: linear-gradient(
        135deg,
        #00c6ff,
        #0072ff
    ) !important;

    color: white !important;

    font-size: 28px !important;

    font-weight: 800 !important;

    box-shadow: 0px 8px 25px rgba(0,0,0,0.4);
}

/* PREDICTION BOX */

.prediction-box {

    background: rgba(255,255,255,0.18);

    backdrop-filter: blur(12px);

    padding: 50px;

    border-radius: 30px;

    text-align: center;

    margin-top: 40px;

    box-shadow: 0px 8px 30px rgba(0,0,0,0.3);
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# TITLE
# ---------------------------------------------------------

st.markdown(
    "<h1 class='main-title'>InstaVision</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p class='subtitle'>Instagram Engagement Rate Prediction</p>",
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# FEATURE CARDS
# ---------------------------------------------------------

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown("""
    <div class='glass'>
        <h1>📈</h1>
        <h2 style='color:white;'>Audience Insights</h2>
        <p style='color:white;'>Analyze audience interaction.</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class='glass'>
        <h1>💖</h1>
        <h2 style='color:white;'>Boost Visibility</h2>
        <p style='color:white;'>Improve content reach.</p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class='glass'>
        <h1>🎯</h1>
        <h2 style='color:white;'>Smart Decisions</h2>
        <p style='color:white;'>Choose best strategy.</p>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown("""
    <div class='glass'>
        <h1>🚀</h1>
        <h2 style='color:white;'>Growth Analytics</h2>
        <p style='color:white;'>Increase followers.</p>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# INPUT SECTION
# ---------------------------------------------------------

left, right = st.columns(2)

with left:

    st.markdown("<div class='glass'>", unsafe_allow_html=True)

    st.subheader("📌 Content Details")

    media_type = st.selectbox(
        "Media Type",
        df['media_type'].unique()
    )

    traffic_source = st.selectbox(
        "Traffic Source",
        df['traffic_source'].unique()
    )

    content_category = st.selectbox(
        "Content Category",
        df['content_category'].unique()
    )

    st.markdown("</div>", unsafe_allow_html=True)

with right:

    st.markdown("<div class='glass'>", unsafe_allow_html=True)

    st.subheader("📈 Performance Inputs")

    likes = st.number_input(
        "Likes",
        0,
        1000000,
        1000
    )

    comments = st.number_input(
        "Comments",
        0,
        100000,
        100
    )

    shares = st.number_input(
        "Shares",
        0,
        100000,
        50
    )

    saves = st.number_input(
        "Saves",
        0,
        100000,
        50
    )

    reach = st.number_input(
        "Reach",
        0,
        10000000,
        5000
    )

    impressions = st.number_input(
        "Impressions",
        0,
        10000000,
        10000
    )

    hashtags_count = st.slider(
        "Hashtags Count",
        0,
        50,
        10
    )

    followers_gained = st.number_input(
        "Followers Gained",
        0,
        100000,
        100
    )

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# INPUT DATAFRAME
# ---------------------------------------------------------

input_df = pd.DataFrame({

    'media_type': [media_type],

    'likes': [likes],

    'comments': [comments],

    'shares': [shares],

    'saves': [saves],

    'reach': [reach],

    'impressions': [impressions],

    'hashtags_count': [hashtags_count],

    'followers_gained': [followers_gained],

    'traffic_source': [traffic_source],

    'content_category': [content_category]
})

# ---------------------------------------------------------
# BUTTON
# ---------------------------------------------------------

st.markdown("<br>", unsafe_allow_html=True)

predict = st.button(
    "🚀 Predict Engagement Rate",
    use_container_width=True
)

# ---------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------

if predict:

    prediction = model.predict(input_df)[0]

    st.markdown(
        f"""
<div class="prediction-box">

<h1 style="font-size:45px; color:white;">
Predicted Engagement Rate
</h1>

<h1 style="font-size:100px; color:#00ffcc;">
{prediction:.2f}%
</h1>

</div>
""",
        unsafe_allow_html=True
    )