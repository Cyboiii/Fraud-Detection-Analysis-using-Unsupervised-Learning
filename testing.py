# app.py

import streamlit as st
import pandas as pd

from pipeline import run_pipeline


# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Fraud Detection Dashboard (Test)",
    layout="wide"
)

st.title("Fraud Detection Dashboard (Testing)")
st.write("Minimal dashboard to test pipeline integration")

# -----------------------------
# Sidebar Controls
# -----------------------------
st.sidebar.header("Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload transaction CSV",
    type=["csv"]
)

generate_llm = st.sidebar.checkbox(
    "Generate LLM Explanations (API)",
    value=False
)

export_report = st.sidebar.checkbox(
    "Export Fraud Report CSV",
    value=False
)

run_button = st.sidebar.button("Run Pipeline")

# -----------------------------
# Main Logic
# -----------------------------
if run_button:

    if uploaded_file is None:
        st.error("Please upload a CSV file.")
        st.stop()

    # Load data
    df = pd.read_csv(uploaded_file)

    st.subheader("📄 Input Data Preview")
    st.dataframe(df.head(), use_container_width=True)

    with st.spinner("Running fraud detection pipeline..."):
        processed_df, anomalies_df = run_pipeline(
            df,
            generate_llm=generate_llm,
            export_report=export_report
        )

    st.success("Pipeline executed successfully!")

    # -----------------------------
    # Metrics
    # -----------------------------
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", len(processed_df))
    col2.metric("Fraud Detected", len(anomalies_df))
    col3.metric(
        "Fraud Rate",
        f"{(len(anomalies_df) / len(processed_df)) * 100:.2f}%"
        if len(processed_df) > 0 else "0%"
    )

    # -----------------------------
    # Anomalies Table
    # -----------------------------
    st.subheader("🚨 Detected Fraud Transactions")

    if len(anomalies_df) == 0:
        st.info("No fraudulent transactions detected.")
    else:
        st.dataframe(
            anomalies_df,
            use_container_width=True
        )

        # Download button
        csv = anomalies_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Fraud CSV",
            data=csv,
            file_name="fraud_transactions.csv",
            mime="text/csv"
        )

    # -----------------------------
    # Optional LLM Explanation Preview
    # -----------------------------
    if generate_llm and "llm_explanation" in anomalies_df.columns:
        st.subheader("LLM Explanations (Preview)")

        for idx, row in anomalies_df.head(3).iterrows():
            st.markdown(f"**Transaction ID:** {row.get('TransactionID', idx)}")
            st.code(row["llm_explanation"])