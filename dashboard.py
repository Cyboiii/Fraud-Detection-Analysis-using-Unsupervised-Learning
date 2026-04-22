import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from pipeline import run_pipeline


# =============================
# Session State Initialization
# =============================
if "processed_df" not in st.session_state:
    st.session_state.processed_df = None

if "anomalies_df" not in st.session_state:
    st.session_state.anomalies_df = None

if "pipeline_ran" not in st.session_state:
    st.session_state.pipeline_ran = False


# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    layout="wide"
)

st.title("🛡️ Fraud Detection Dashboard")
st.caption("Automated anomaly detection with alerting & investigation support")


# -----------------------------
# Sidebar Controls
# -----------------------------
st.sidebar.header("Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload transaction CSV",
    type=["csv"]
)

generate_llm = st.sidebar.checkbox(
    "Generate LLM explanations (optional)",
    value=False
)

search_only_anomalies = st.sidebar.checkbox(
    "Search only anomalies",
    value=True
)

run_btn = st.sidebar.button("🚀 Run Analysis")


# -----------------------------
# Run Pipeline (ONLY ON CLICK)
# -----------------------------
if run_btn:

    if uploaded_file is None:
        st.error("Please upload a CSV file.")
        st.stop()

    df = pd.read_csv(uploaded_file)

    with st.spinner("Running fraud detection pipeline..."):
        processed_df, anomalies_df = run_pipeline(
            df,
            generate_llm=generate_llm,
            export_report=True   # AUTO EXPORT (Option B)
        )

    # Store in session state
    st.session_state.processed_df = processed_df
    st.session_state.anomalies_df = anomalies_df
    st.session_state.pipeline_ran = True

    # =============================
    # ALERT / NOTIFICATION SYSTEM
    # =============================
    if len(anomalies_df) > 0:
        st.error(f"🚨 ALERT: {len(anomalies_df)} suspicious transactions detected!")
        st.info("📁 Anomaly report automatically saved to `anomalies_detected/` folder.")
    else:
        st.success("✅ No suspicious transactions found. System operating normally.")


# =====================================================
# EVERYTHING BELOW USES STORED RESULTS
# =====================================================
if st.session_state.pipeline_ran:

    processed_df = st.session_state.processed_df
    anomalies_df = st.session_state.anomalies_df

    # =====================================================
    # SECTION 1: GRAPHS
    # =====================================================
    st.subheader("📊 Transaction Overview")

    col1, col2 = st.columns(2)

    with col1:
        counts = processed_df["anomaly_flag"].value_counts()
        fig, ax = plt.subplots()
        ax.bar(
            ["Normal", "Anomaly"],
            counts.reindex([0, 1], fill_value=0)
        )
        ax.set_title("Normal vs Fraud Transactions")
        st.pyplot(fig)

    with col2:
        if "Channel" in processed_df.columns and len(anomalies_df) > 0:
            channel_fraud = anomalies_df.groupby("Channel").size()
            fig, ax = plt.subplots()
            channel_fraud.plot(kind="bar", ax=ax)
            ax.set_title("Fraud Count by Channel")
            st.pyplot(fig)
        else:
            st.info("Channel data not available for fraud chart.")

    # =====================================================
    # SECTION 2: SUMMARY METRICS
    # =====================================================
    st.subheader("📌 Summary")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Transactions", len(processed_df))
    c2.metric("Anomalies Detected", len(anomalies_df))
    c3.metric(
        "Anomaly Rate",
        f"{(len(anomalies_df) / len(processed_df)) * 100:.2f}%"
        if len(processed_df) else "0%"
    )

    # =====================================================
    # SECTION 3: SEARCH & FILTER
    # =====================================================
    st.subheader("🔎 Search & Filter Transactions")

    search_df = anomalies_df if search_only_anomalies else processed_df

    filter_col = st.selectbox(
        "Select filter column (optional)",
        options=["None"] + list(search_df.columns)
    )

    search_value = st.text_input(
        "Enter search value (partial match allowed)"
    )

    if filter_col != "None" and search_value.strip() != "":
        search_df = search_df[
            search_df[filter_col]
            .astype(str)
            .str.contains(search_value, case=False, na=False)
        ]

    st.caption(f"Showing {len(search_df)} matching records")

    # =====================================================
    # SECTION 4: RESULTS TABLE (CLEAN VIEW)
    # =====================================================
    st.subheader("📄 Results Table")

    display_cols = [
        c for c in search_df.columns
        if c != "llm_explanation"
    ]

    st.dataframe(
        search_df[display_cols],
        use_container_width=True,
        height=350
    )

    # =====================================================
    # SECTION 5: LLM EXPLANATION (READABLE)
    # =====================================================
    if generate_llm and "llm_explanation" in search_df.columns and len(search_df) > 0:

        st.subheader("🧠 LLM Explanation (Anomalies Only)")

        selected_index = st.selectbox(
            "Select transaction index",
            options=search_df.index.tolist()
        )

        explanation = search_df.loc[selected_index, "llm_explanation"]

        if pd.notna(explanation):
            st.text_area(
                "LLM Explanation",
                explanation,
                height=220
            )
        else:
            st.info("No LLM explanation available for this transaction.")