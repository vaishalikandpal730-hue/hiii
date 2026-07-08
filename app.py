import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from datetime import datetime

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="SentinelPay | AI Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# CUSTOM CSS — cybersecurity / SOC dashboard look
# ----------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');

html, body, [class*="css"]  {
    font-family: 'Space Grotesk', sans-serif;
}
code, .mono { font-family: 'JetBrains Mono', monospace; }

/* App background gradient */
.stApp {
    background: radial-gradient(circle at 15% 0%, #10182b 0%, #0B0F19 45%, #070a12 100%);
}

/* Hide default streamlit chrome */
#MainMenu, footer, header {visibility: hidden;}

/* Hero banner */
.hero {
    padding: 1.6rem 2rem;
    border-radius: 16px;
    background: linear-gradient(135deg, rgba(0,229,160,0.10), rgba(0,120,255,0.06));
    border: 1px solid rgba(0,229,160,0.25);
    margin-bottom: 1.4rem;
}
.hero h1 {
    font-size: 2rem;
    font-weight: 700;
    margin: 0;
    color: #E6EDF3;
    letter-spacing: -0.5px;
}
.hero h1 span { color: #00E5A0; }
.hero p { color: #8FA0B3; margin-top: 0.4rem; font-size: 0.95rem; }

/* KPI Cards */
.kpi-card {
    background: #131A2A;
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    box-shadow: 0 0 0 1px rgba(0,229,160,0.03);
}
.kpi-label { color: #8FA0B3; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 1px; }
.kpi-value { font-size: 1.75rem; font-weight: 700; color: #E6EDF3; margin-top: 0.2rem; }
.kpi-sub { font-size: 0.78rem; color: #5FE3B3; margin-top: 0.15rem; }

/* Verdict badges */
.badge-safe {
    background: rgba(0,229,160,0.12); color: #00E5A0; border: 1px solid rgba(0,229,160,0.4);
    padding: 0.9rem 1.2rem; border-radius: 12px; font-weight: 700; font-size: 1.1rem; text-align:center;
}
.badge-fraud {
    background: rgba(255,70,90,0.12); color: #FF5C6C; border: 1px solid rgba(255,70,90,0.4);
    padding: 0.9rem 1.2rem; border-radius: 12px; font-weight: 700; font-size: 1.1rem; text-align:center;
}

/* Section headers */
.section-title { font-size: 1.15rem; font-weight: 700; color: #E6EDF3; margin: 1.2rem 0 0.6rem 0; border-left: 3px solid #00E5A0; padding-left: 0.6rem;}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0D1220;
    border-right: 1px solid rgba(255,255,255,0.05);
}

/* Buttons */
.stButton>button {
    background: linear-gradient(135deg, #00E5A0, #00B8D9);
    color: #05140F;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.4rem;
}
.stButton>button:hover { filter: brightness(1.08); }

/* dataframe */
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# DATA + MODEL (cached)
# ----------------------------------------------------------------------------
CAT_COLS = ["transaction_type", "payment_mode", "device_type", "device_location", "is_international"]

@st.cache_resource(show_spinner="Booting up SentinelPay engine...")
def load_and_train():
    df_raw = pd.read_csv("Digital_Payment_Fraud_Detection_Dataset.csv")
    df = df_raw.copy()

    encoders = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    model_df = df.drop(["transaction_id", "user_id"], axis=1)
    X = model_df.drop("fraud_label", axis=1)
    y = model_df["fraud_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = DecisionTreeClassifier(random_state=42, max_depth=8, class_weight="balanced")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    return {
        "df_raw": df_raw, "encoders": encoders, "model": model,
        "feature_cols": list(X.columns), "accuracy": acc, "cm": cm,
        "report": report, "importance": importance,
    }

assets = load_and_train()
df_raw = assets["df_raw"]
model = assets["model"]
encoders = assets["encoders"]
feature_cols = assets["feature_cols"]

def encode_and_predict(record: dict):
    row = []
    for col in feature_cols:
        if col in CAT_COLS:
            le = encoders[col]
            row.append(int(le.transform([record[col]])[0]))
        else:
            row.append(record[col])
    X_new = pd.DataFrame([row], columns=feature_cols)
    pred = model.predict(X_new)[0]
    proba = model.predict_proba(X_new)[0][1]
    return pred, proba

# ----------------------------------------------------------------------------
# SIDEBAR NAV
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ SentinelPay")
    st.caption("AI-Powered Payment Fraud Detection")
    page = st.radio(
        "Navigate",
        ["🏠 Overview", "🔍 Live Transaction Check", "📂 Batch Scan", "📊 Model Insights", "ℹ️ About"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption(f"Model: Decision Tree Classifier")
    st.caption(f"Accuracy: **{assets['accuracy']*100:.2f}%**")
    st.caption(f"Records analyzed: **{len(df_raw):,}**")
    st.markdown("---")
    st.caption("Built with Streamlit + scikit-learn")

# ----------------------------------------------------------------------------
# HERO
# ----------------------------------------------------------------------------
st.markdown(f"""
<div class="hero">
    <h1>🛡️ Sentinel<span>Pay</span> — AI Fraud Detection Console</h1>
    <p>Real-time transaction risk scoring powered by machine learning · Trained on {len(df_raw):,} transactions</p>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# PAGE: OVERVIEW
# ============================================================================
if page == "🏠 Overview":
    fraud_count = int(df_raw["fraud_label"].sum())
    genuine_count = len(df_raw) - fraud_count
    fraud_rate = fraud_count / len(df_raw) * 100
    avg_amt = df_raw["transaction_amount"].mean()

    c1, c2, c3, c4 = st.columns(4)
    for col, label, value, sub in zip(
        [c1, c2, c3, c4],
        ["Total Transactions", "Flagged as Fraud", "Fraud Rate", "Avg Transaction"],
        [f"{len(df_raw):,}", f"{fraud_count:,}", f"{fraud_rate:.2f}%", f"₹{avg_amt:,.0f}"],
        ["dataset volume", "high-risk records", "of all transactions", "per transaction"],
    ):
        col.markdown(f"""<div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-title">Transaction Landscape</div>', unsafe_allow_html=True)
    cc1, cc2 = st.columns(2)

    with cc1:
        pie_df = pd.DataFrame({
            "Status": ["Genuine", "Fraud"],
            "Count": [genuine_count, fraud_count]
        })
        fig = px.pie(pie_df, names="Status", values="Count", hole=0.55,
                     color="Status", color_discrete_map={"Genuine": "#00E5A0", "Fraud": "#FF5C6C"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#E6EDF3", legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig, use_container_width=True)

    with cc2:
        loc_df = df_raw.groupby("device_location")["fraud_label"].agg(["count", "sum"]).reset_index()
        loc_df["fraud_rate_%"] = (loc_df["sum"] / loc_df["count"] * 100).round(2)
        fig2 = px.bar(loc_df, x="device_location", y="fraud_rate_%", color="fraud_rate_%",
                      color_continuous_scale=["#131A2A", "#00E5A0", "#FF5C6C"],
                      labels={"device_location": "City", "fraud_rate_%": "Fraud Rate (%)"})
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font_color="#E6EDF3", coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    cc3, cc4 = st.columns(2)
    with cc3:
        fig3 = px.histogram(df_raw, x="transaction_amount", nbins=40, color_discrete_sequence=["#00B8D9"])
        fig3.update_layout(title="Transaction Amount Distribution", paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)", font_color="#E6EDF3")
        st.plotly_chart(fig3, use_container_width=True)
    with cc4:
        hour_df = df_raw.groupby("transaction_hour")["fraud_label"].mean().reset_index()
        hour_df["fraud_label"] *= 100
        fig4 = px.line(hour_df, x="transaction_hour", y="fraud_label", markers=True,
                        color_discrete_sequence=["#FF5C6C"])
        fig4.update_layout(title="Fraud Rate by Hour of Day (%)", paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)", font_color="#E6EDF3",
                            xaxis_title="Hour", yaxis_title="Fraud Rate (%)")
        st.plotly_chart(fig4, use_container_width=True)

# ============================================================================
# PAGE: LIVE TRANSACTION CHECK
# ============================================================================
elif page == "🔍 Live Transaction Check":
    st.markdown('<div class="section-title">Score a Single Transaction</div>', unsafe_allow_html=True)
    st.caption("Enter transaction details to get an instant AI risk verdict.")

    with st.form("txn_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            transaction_amount = st.number_input("Transaction Amount (₹)", min_value=0.0, value=5000.0, step=100.0)
            transaction_type = st.selectbox("Transaction Type", sorted(df_raw["transaction_type"].unique()))
            payment_mode = st.selectbox("Payment Mode", sorted(df_raw["payment_mode"].unique()))
            device_type = st.selectbox("Device Type", sorted(df_raw["device_type"].unique()))
        with col2:
            device_location = st.selectbox("Device Location", sorted(df_raw["device_location"].unique()))
            account_age_days = st.number_input("Account Age (days)", min_value=0, value=500)
            transaction_hour = st.slider("Transaction Hour", 0, 23, 14)
            is_international = st.selectbox("International Transaction?", ["No", "Yes"])
        with col3:
            previous_failed_attempts = st.number_input("Previous Failed Attempts", min_value=0, value=0)
            avg_transaction_amount = st.number_input("User's Avg Transaction Amount (₹)", min_value=0.0, value=15000.0)
            ip_risk_score = st.slider("IP Risk Score", 0.0, 1.0, 0.3)
            login_attempts_last_24h = st.number_input("Login Attempts (last 24h)", min_value=0, value=2)

        submitted = st.form_submit_button("🛡️ Analyze Transaction", use_container_width=True)

    if submitted:
        record = {
            "transaction_amount": transaction_amount,
            "transaction_type": transaction_type,
            "payment_mode": payment_mode,
            "device_type": device_type,
            "device_location": device_location,
            "account_age_days": account_age_days,
            "transaction_hour": transaction_hour,
            "previous_failed_attempts": previous_failed_attempts,
            "avg_transaction_amount": avg_transaction_amount,
            "is_international": 1 if is_international == "Yes" else 0,
            "ip_risk_score": ip_risk_score,
            "login_attempts_last_24h": login_attempts_last_24h,
        }
        pred, proba = encode_and_predict(record)

        r1, r2 = st.columns([1, 1.4])
        with r1:
            if pred == 0:
                st.markdown(f'<div class="badge-safe">✅ GENUINE TRANSACTION</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="badge-fraud">🚨 FRAUD ALERT</div>', unsafe_allow_html=True)
            st.markdown(f"<br>", unsafe_allow_html=True)
            st.metric("Fraud Probability", f"{proba*100:.1f}%")
            st.progress(min(max(proba, 0.0), 1.0))
            st.caption(f"Scored at {datetime.now().strftime('%H:%M:%S')}")

        with r2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba * 100,
                number={"suffix": "%", "font": {"color": "#E6EDF3"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#8FA0B3"},
                    "bar": {"color": "#FF5C6C" if pred == 1 else "#00E5A0"},
                    "bgcolor": "#131A2A",
                    "steps": [
                        {"range": [0, 40], "color": "rgba(0,229,160,0.15)"},
                        {"range": [40, 70], "color": "rgba(255,193,7,0.15)"},
                        {"range": [70, 100], "color": "rgba(255,70,90,0.15)"},
                    ],
                },
                title={"text": "Risk Score", "font": {"color": "#E6EDF3"}},
            ))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#E6EDF3", height=280,
                               margin=dict(t=40, b=10, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# PAGE: BATCH SCAN
# ============================================================================
elif page == "📂 Batch Scan":
    st.markdown('<div class="section-title">Bulk Transaction Screening</div>', unsafe_allow_html=True)
    st.caption("Upload a CSV with the same columns as the training dataset (excluding fraud_label) to screen many transactions at once.")

    st.code(", ".join([c for c in feature_cols]), language="text")

    uploaded = st.file_uploader("Upload transactions CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in feature_cols if c not in batch_df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            enc_df = batch_df.copy()
            for col in CAT_COLS:
                if col in encoders:
                    le = encoders[col]
                    enc_df[col] = enc_df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
                    enc_df[col] = le.transform(enc_df[col])
            X_batch = enc_df[feature_cols]
            preds = model.predict(X_batch)
            probs = model.predict_proba(X_batch)[:, 1]

            batch_df["fraud_prediction"] = np.where(preds == 1, "Fraud", "Genuine")
            batch_df["fraud_probability_%"] = (probs * 100).round(2)

            fraud_n = int((preds == 1).sum())
            k1, k2, k3 = st.columns(3)
            k1.metric("Transactions Scanned", f"{len(batch_df):,}")
            k2.metric("Flagged Fraud", f"{fraud_n:,}")
            k3.metric("Fraud Rate", f"{fraud_n/len(batch_df)*100:.2f}%")

            def highlight_fraud(row):
                color = "background-color: rgba(255,70,90,0.15)" if row["fraud_prediction"] == "Fraud" else ""
                return [color] * len(row)

            st.dataframe(batch_df.style.apply(highlight_fraud, axis=1), use_container_width=True, height=400)

            csv_out = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Scored Results", csv_out, "fraud_scan_results.csv", "text/csv",
                                use_container_width=True)

# ============================================================================
# PAGE: MODEL INSIGHTS
# ============================================================================
elif page == "📊 Model Insights":
    st.markdown('<div class="section-title">Model Performance</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    report = assets["report"]
    m1.metric("Accuracy", f"{assets['accuracy']*100:.2f}%")
    m2.metric("Precision (Fraud)", f"{report['1']['precision']*100:.1f}%")
    m3.metric("Recall (Fraud)", f"{report['1']['recall']*100:.1f}%")
    m4.metric("F1-Score (Fraud)", f"{report['1']['f1-score']*100:.1f}%")

    cc1, cc2 = st.columns(2)
    with cc1:
        cm = assets["cm"]
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                         labels=dict(x="Predicted", y="Actual", color="Count"),
                         x=["Genuine", "Fraud"], y=["Genuine", "Fraud"])
        fig.update_layout(title="Confusion Matrix", paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0)", font_color="#E6EDF3")
        st.plotly_chart(fig, use_container_width=True)
    with cc2:
        imp = assets["importance"]
        fig2 = px.bar(imp, x="Importance", y="Feature", orientation="h",
                       color="Importance", color_continuous_scale=["#131A2A", "#00E5A0"])
        fig2.update_layout(title="Feature Importance", paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)", font_color="#E6EDF3",
                            coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="section-title">Full Classification Report</div>', unsafe_allow_html=True)
    report_df = pd.DataFrame(report).transpose().round(3)
    st.dataframe(report_df, use_container_width=True)

# ============================================================================
# PAGE: ABOUT
# ============================================================================
elif page == "ℹ️ About":
    st.markdown('<div class="section-title">About This Project</div>', unsafe_allow_html=True)
    st.markdown("""
This is an **AI-powered Digital Payment Fraud Detection** system built as a cybersecurity/ML project.

**Pipeline**
1. Data cleaning & label encoding of categorical fields
2. Train/test split (80/20, stratified)
3. Decision Tree Classifier trained on transaction behavior features
4. Real-time and batch scoring exposed through this Streamlit console

**Features used for scoring**
- Transaction amount, type, payment mode
- Device type & location
- Account age, transaction hour
- Previous failed attempts, average transaction amount
- International flag, IP risk score, login attempts in last 24h

**Disclaimer:** This is a portfolio/academic project trained on a synthetic dataset. It is not a production fraud engine and should not be used to make real financial decisions.
""")
    st.markdown('<div class="section-title">Tech Stack</div>', unsafe_allow_html=True)
    st.markdown("`Python` · `Pandas` · `scikit-learn` · `Streamlit` · `Plotly`")
