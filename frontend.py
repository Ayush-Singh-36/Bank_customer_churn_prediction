import os
import pickle as pk
import pandas as pd
import numpy as np
import streamlit as st

# ==========================================
# 1. STREAMLIT PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="📊 Credit Card Churn Analytics", 
    layout="wide"
)

MODEL_PATH = "model_artifacts.pkl"

# ==========================================
# 2. ARTIFACT LOADING LOGIC
# ==========================================
@st.cache_resource
def load_all_artifacts(path: str):
    """Loads model, encoder, and scaler from Colab saved dictionary."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as file:
            artifacts = pk.load(file)
            if isinstance(artifacts, dict):
                return artifacts
            return None
    except Exception:
        return None

artifacts = load_all_artifacts(MODEL_PATH)

if artifacts is None:
    st.error(f"❌ Error: `{MODEL_PATH}` not found in project directory or is corrupted.")
    st.stop()

# Extract components
model = artifacts.get("model")
encoder = artifacts.get("encoder")
scaler = artifacts.get("scaler")

# Explicit Type Guard for Pylance / IDE static checking
if model is None or encoder is None or scaler is None:
    st.error("❌ Error: One or more required artifacts ('model', 'encoder', 'scaler') are missing inside `model_artifacts.pkl`.")
    st.stop()

# ==========================================
# 3. STREAMLIT UI LAYOUT & INTERFACE
# ==========================================
st.title("Credit Card Churn Prediction Dashboard")
st.caption("Direct Model Inference Core matching Colab GaussianNB Architecture")

# Input Collection Form
with st.form("global_features_ingest_form"):
    st.subheader("📁 Categorical Feature Inputs")

    col1, col2 = st.columns(2)
    with col1:
        category_gender = st.selectbox("Gender", ["F", "M"])
    with col2:
        category_education = st.selectbox(
            "Education Level",
            [
                "Uneducated",
                "High School",
                "College",
                "Graduate",
                "Post-Graduate",
                "Doctorate",
                "Unknown",
            ],
        )

    col3, col4 = st.columns(2)
    with col3:
        category_marital_status = st.selectbox(
            "Marital Status", ["Married", "Single", "Divorced", "Unknown"]
        )
    with col4:
        category_income_status = st.selectbox(
            "Income Category",
            [
                "Less than $40K",
                "$40K - $60K",
                "$60K - $80K",
                "$80K - $120K",
                "$120K +",
                "Unknown",
            ],
        )

    category_card = st.selectbox(
        "Card Category", ["Blue", "Silver", "Gold", "Platinum"]
    )

    st.markdown("---")
    st.subheader("🔢 Numerical Feature Metrics")

    col_1, col_2, col_3, col_4 = st.columns(4)
    with col_1:
        num_customer_age = st.slider("Customer Age", 26, 73, 46)
    with col_2:
        num_dependent_count = st.slider("Dependent Count", 0, 5, 2)
    with col_3:
        num_months_on_book = st.slider("Months on Book", 13, 56, 35)
    with col_4:
        num_total_relationship_count = st.slider(
            "Total Relationship Count", 1, 6, 3
        )

    col_5, col_6, col_7, col_8 = st.columns(4)
    with col_5:
        num_months_inactive_12_mon = st.slider(
            "Months Inactive (12 mon)", 0, 6, 2
        )
    with col_6:
        num_contacts_count_12_mon = st.slider(
            "Contacts Count (12 mon)", 0, 6, 2
        )
    with col_7:
        num_credit_limit = st.number_input(
            "Credit Limit",
            min_value=1438.3,
            max_value=34516.000,
            value=8631.95,
        )
    with col_8:
        num_total_revolving_bal = st.number_input(
            "Total Revolving Bal", min_value=0.0, max_value=2517.000, value=1162.81
        )

    col_9, col_10, col_11, col_12 = st.columns(4)
    with col_9:
        num_avg_open_to_buy = st.number_input(
            "Avg Open to Buy", min_value=3.0, max_value=34516.000, value=7469.0
        )
    with col_10:
        num_total_amt_chng_q4_q1 = st.number_input(
            "Total Amt Change Q4/Q1", min_value=0.0, max_value=3.397, value=0.76
        )
    with col_11:
        num_total_trans_amt = st.number_input(
            "Total Trans Amt",
            min_value=510.0,
            max_value=18484.000,
            value=4404.08,
        )
    with col_12:
        num_total_trans_ct = st.slider("Total Trans Count", 10, 139, 65)

    col_13, col_14 = st.columns(2)
    with col_13:
        num_total_ct_chng_q4_q1 = st.slider("Total Count Change Q4/Q1", 0.0, 3.7, 0.7)
    with col_14:
        num_avg_utilization_ratio = st.slider(
            "Avg Utilization Ratio", 0.0, 0.999, 0.27
        )

    execute_submission = st.form_submit_button("Run Model Inference")

# ==========================================
# 4. EXACT COLAB INFERENCE REPLICATION
# ==========================================
if execute_submission:
    try:
        # 1. Categorical DF matching exact Colab order & column names
        cat_data = pd.DataFrame([{
            "Gender": category_gender,
            "Education_Level": category_education,
            "Marital_Status": category_marital_status,
            "Income_Category": category_income_status,
            "Card_Category": category_card
        }])

        # 2. Numerical DF matching exact Colab order & column names
        num_data = pd.DataFrame([{
            "Customer_Age": num_customer_age,
            "Dependent_count": num_dependent_count,
            "Months_on_book": num_months_on_book,
            "Total_Relationship_Count": num_total_relationship_count,
            "Months_Inactive_12_mon": num_months_inactive_12_mon,
            "Contacts_Count_12_mon": num_contacts_count_12_mon,
            "Credit_Limit": num_credit_limit,
            "Total_Revolving_Bal": num_total_revolving_bal,
            "Avg_Open_To_Buy": num_avg_open_to_buy,
            "Total_Amt_Chng_Q4_Q1": num_total_amt_chng_q4_q1,
            "Total_Trans_Amt": num_total_trans_amt,
            "Total_Trans_Ct": num_total_trans_ct,
            "Total_Ct_Chng_Q4_Q1": num_total_ct_chng_q4_q1,
            "Avg_Utilization_Ratio": num_avg_utilization_ratio
        }])

        # 3. Transform Categoricals using loaded OneHotEncoder
        encoded_cat = encoder.transform(cat_data)

        # 4. Horizontal Stack: [Categorical First, Numerical Second] (exact Colab setup)
        raw_combined = np.hstack((encoded_cat, num_data.values))

        # 5. Scale using loaded StandardScaler
        scaled_features = scaler.transform(raw_combined)

        # 6. Predict Probabilities using GaussianNB
        probabilities = model.predict_proba(scaled_features)[0]

        # In sklearn, model.classes_ keeps class order:
        # Index of 'Attrited Customer' vs 'Existing Customer'
        classes = list(model.classes_)
        attrited_index = classes.index('Attrited Customer') if 'Attrited Customer' in classes else 1
        
        churn_probability_pct = round(probabilities[attrited_index] * 100, 2)

        with st.expander("🔍 Model Inspector Panel", expanded=False):
            st.write("**Model Classes:**", classes)
            st.write("**Raw Class Probabilities:**", dict(zip(classes, probabilities)))
            st.write(f"**Feature Matrix Shape:** {scaled_features.shape}")

        st.markdown("### 📊 Churn Probability Analysis")
        st.metric(
            label="Customer Churn Risk Probability",
            value=f"{churn_probability_pct}%",
        )
        st.progress(int(churn_probability_pct))

        if churn_probability_pct >= 50.0:
            st.error(
                f"⚠️ **High Churn Risk Detected** ({churn_probability_pct}% probability)"
            )
        else:
            st.success(
                f"✅ **Low Churn Risk / Retained** ({churn_probability_pct}% probability)"
            )

    except Exception as e:
        st.error(f"Execution Error during model prediction: {str(e)}")