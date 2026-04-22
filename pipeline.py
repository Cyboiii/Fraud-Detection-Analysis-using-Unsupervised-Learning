# pipeline.py

import pandas as pd
import numpy as np
import os
import time
from datetime import datetime
import requests

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import IsolationForest


# ===============================
# 🔐 API CONFIG
# ===============================
API_KEY = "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"


# ===============================
# 🧠 PROMPT BUILDER
# ===============================
def build_prompt(row):
    return f"""
You are a professional fraud detection analyst.

Transaction Details:
- Amount: {row.get('TransactionAmount')}
- Login Attempts: {row.get('LoginAttempts')}
- Channel: {row.get('Channel')}
- Device Shared Count: {row.get('device_shared_count')}
- Account Device Count: {row.get('account_device_count')}
- Transaction Hour: {row.get('transaction_hour')}
- Account Balance: {row.get('AccountBalance')}

Give a short fraud risk explanation.
"""


# ===============================
# 🤖 SAFE LLM CALL
# ===============================
def get_llm_explanation(prompt):
    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "openai/gpt-oss-120b",
                "messages": [
                    {"role": "system", "content": "You are a fraud analyst."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.2
            },
            timeout=15
        )

        return response.json()["choices"][0]["message"]["content"].strip()

    except Exception as e:
        return f"LLM unavailable: {str(e)}"


# ===============================
# 🚀 MAIN PIPELINE
# ===============================
def run_pipeline(input_df, generate_llm=False, export_report=True):

    df = input_df.copy()

    # ----------------------------
    # Feature Engineering
    # ----------------------------
    df['device_shared_count'] = df.groupby('DeviceID')['AccountID'].transform('nunique')
    df['account_device_count'] = df.groupby('AccountID')['DeviceID'].transform('nunique')

    df['TransactionDate'] = pd.to_datetime(df['TransactionDate'], errors='coerce')
    df['transaction_hour'] = df['TransactionDate'].dt.hour

    # ----------------------------
    # Rule-based safe tag
    # ----------------------------
    df['is_known_safe'] = ((df['LoginAttempts'] == 1) & (df['transaction_hour'].between(6, 22))).astype(int)

    # ----------------------------
    # Model Prep
    # ----------------------------
    model_df = df.drop(columns=[
        'TransactionID', 'TransactionDate', 'DeviceID',
        'AccountID', 'is_known_safe'
    ], errors='ignore')

    for col in model_df.select_dtypes(include='object').columns:
        model_df[col] = LabelEncoder().fit_transform(model_df[col].astype(str))

    scaler = StandardScaler()
    X = scaler.fit_transform(model_df.fillna(0))

    # ----------------------------
    # Isolation Forest
    # ----------------------------
    iso = IsolationForest(contamination=0.05, random_state=42)
    df['anomaly_flag'] = (iso.fit_predict(X) == -1).astype(int)

    anomalies = df[df['anomaly_flag'] == 1].copy()

    # ----------------------------
    # LLM Layer (Optional)
    # ----------------------------
    if generate_llm and len(anomalies) > 0:
        explanations = []
        for _, row in anomalies.iterrows():
            explanations.append(get_llm_explanation(build_prompt(row)))
            time.sleep(1)
        anomalies['llm_explanation'] = explanations
        df.loc[anomalies.index, 'llm_explanation'] = explanations

    # ----------------------------
    # AUTOMATED EXPORT (OPTION B)
    # ----------------------------
    if export_report and len(anomalies) > 0:
        os.makedirs("anomalies_detected", exist_ok=True)
        file_name = f"anomalies_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        anomalies.to_csv(f"anomalies_detected/{file_name}", index=False)

    return df, anomalies