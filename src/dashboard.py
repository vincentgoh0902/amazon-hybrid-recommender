import streamlit as st
import requests
import os

# --- NETWORK CONFIGURATION ---
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Amazon Hybrid Engine", layout="wide")

# --- CUSTOM CSS ---
st.markdown("""
<style>
    /* 1. CARD STYLE */
    .product-card {
        background-color: #f0f2f6;
        color: #31333F;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 15px;
        border-left: 5px solid #ff9900;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.05);
    }
    
    @media (prefers-color-scheme: dark) {
        .product-card {
            background-color: #262730;
            color: #FAFAFA;
        }
    }

    .reason-tag {
        font-size: 13px;
        color: #555;
        font-style: italic;
        margin-top: 8px;
        display: block;
    }

    .algo-badge {
        font-size: 10px;
        color: #FFFFFF;
        background-color: #4CAF50;
        padding: 2px 6px;
        border-radius: 4px;
        margin-left: 10px;
        font-family: monospace;
        vertical-align: middle;
        text-transform: uppercase;
        font-weight: bold;
    }

    .match-score {
        color: #ff9900;
        font-weight: bold;
        font-size: 14px;
    }
    
    .history-card {
        padding: 10px;
        border-radius: 5px;
        background-color: #e0e0e0; 
        color: #333; 
        margin-bottom: 10px; 
        border-left: 4px solid #555;
    }
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/a/a9/Amazon_logo.svg/2560px-Amazon_logo.svg.png", width=150)
st.sidebar.header("User Simulator")

# Sidebar information on dataset scope
st.sidebar.info(
    "⚠️ **Dataset Scope**\n\n"
    "This model is trained exclusively on **Amazon Electronics** metadata.\n\n"
    "Searches for clothing, food, or books will yield irrelevant results."
)

# Toggle between Existing Customer and New Visitor
user_type = st.sidebar.radio("Select User Type:", ["Existing Customer", "New Visitor (Cold Start)"])

# Dynamic input based on user type
user_id = 42
search_query = ""

if user_type == "Existing Customer":
    user_id = st.sidebar.number_input("Customer ID", min_value=0, value=42)
    st.sidebar.caption("Simulating a user with purchase history (Graph Only).")
else:
    search_query = st.sidebar.text_input("Enter Interest", "Gaming Mouse")
    st.sidebar.caption("Simulating a new user (BERT + Graph Pivot).")

k_items = st.sidebar.slider("Number of Recommendations", 1, 10, 5)
run_btn = st.sidebar.button("Generate Recommendations", type="primary")

# --- MAIN LOGIC ---
st.title("Personalised Recommendation Engine")
st.caption("Powered by Graph Neural Networks & BERT Semantic Search")
st.markdown("---")

if run_btn:
    try:
        # Path A: Existing User
        if user_type == "Existing Customer":
            with st.spinner(f"Analysing purchase history for Customer #{user_id}..."):
                response = requests.get(f"{API_URL}/recommend/{user_id}?k={k_items}")
                
            if response.status_code == 200:
                data = response.json()
                recs = data.get("recommendations", [])
                history = data.get("history", [])
                
                col1, col2 = st.columns([1, 1])
                
                # Left column: Purchase History
                with col1:
                    st.subheader("🛒 Past Purchases")
                    st.caption("What this user actually bought:")
                    if not history:
                        st.info("No history found for this user ID.")
                    else:
                        for item in history:
                            st.markdown(f"""
                            <div class="history-card">
                                <small><b>{item['title']}</b></small>
                            </div>
                            """, unsafe_allow_html=True)

                # Right column: Recommendations
                with col2:
                    st.subheader("✨ Recommendations")
                    st.caption("Predicted by LightGCN:")
                    for item in recs:
                        score_pct = item['score'] * 100
                        
                        display_reason = item.get('display_reason', 'Recommended for you')
                        algorithm = item.get('algorithm', 'Model')
                        
                        st.markdown(f"""
                        <div class="product-card">
                            <div>
                                <h4 style="margin:0; color:#ff9900;">{item['title']}</h4>
                                <p style="margin:5px 0 0 0; font-size:14px;">
                                    Match: <span class="match-score">{score_pct:.1f}%</span>
                                    <span class="algo-badge">{algorithm}</span>
                                </p>
                                <div class="reason-tag">💡 {display_reason}</div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                st.error(f"API Error: {response.status_code}")

        # Path B: New User
        else:
            if not search_query:
                st.warning("Please enter a search term.")
            else:
                with st.spinner(f"Running Hybrid Pivot for '{search_query}'..."):
                    response = requests.get(f"{API_URL}/search?query={search_query}&k={k_items}")
                    
                if response.status_code == 200:
                    data = response.json()
                    recs = data.get("recommendations", [])
                    
                    # Low Confidence Warning
                    if recs and recs[0]['score'] < 0.35:
                        st.warning(
                            f"⚠️ Low Match Confidence ({recs[0]['score']*100:.1f}%). "
                            f"The model is struggling to match '{search_query}'. "
                            "Ensure you are searching for electronics (e.g., cables, cameras, screens)."
                        )
                    
                    st.subheader(f"✨ Results for '{search_query}'")
                    st.caption("Using BERT to match intent, then LightGCN to find complements.")
                    
                    for item in recs:
                        score_pct = item['score'] * 100
                        
                        display_reason = item.get('display_reason', 'Matched Query')
                        algorithm = item.get('algorithm', 'Hybrid')
                        
                        st.markdown(f"""
                        <div class="product-card">
                            <div>
                                <h4 style="margin:0; color:#ff9900;">{item['title']}</h4>
                                <p style="margin:5px 0 0 0; font-size:14px;">
                                    Match: <span class="match-score">{score_pct:.1f}%</span>
                                    <span class="algo-badge">{algorithm}</span>
                                </p>
                                <div class="reason-tag">💡 {display_reason}</div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.error(f"API Error: {response.status_code}")

    except requests.exceptions.ConnectionError:
        st.error(f"Connection Failed. Tried connecting to: {API_URL}")
        st.info("💡 Tip: If running locally, check your .env file. If in Docker, make sure containers are running.")