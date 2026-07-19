import os
import streamlit as st
import requests

st.set_page_config(
    page_title = "📊 Generalized Model Analytics Port",
    layout = "wide"
)

BACKEND_API_URL = os.getenv("BACKEND_API_URL", "http://127.0.0.1:8000/predict")

st.title("Generalized Machine Lwearning Core Dashboard")
st.caption("A template interface panel providing data serialization mappings down to a FastAPI target node")

# Encapsulating input components within a form environment optimizes layout re-runs
with st.form("global_features_ingest_form"):
    # --- BLOCK A: CATEGORICAL DATA ELEMENT GROUPINGS ---
    st.subheader("📁 Categorical Parameter Envelopes")
    col1, col2 = st.columns(2)
    with col1:
        category_gender = st.selectbox(
            "Categorical Gender Selection",
            ["Female", "Male"]
        )
    with col2:
        category_education = st.selectbox(
            "Categorical Education Selection",
            ["Graduate", "High School", "Unknown", "Undeucated", "College", "Post-Graduate", "Doctorate"]
        )
    st.markdown("---")

    col3, col4 = st.columns(2)
    with col3:
        category_marital_status = st.selectbox(
            "Categorical Marital Status Selection",
            ["Married", "Single", "Unknown", "Divorced"]
        )
    with col4:
        category_income_status = st.selectbox(
            "Categorical Income Selection",
            ["Less than $40K", "$40K - $60K", "$80K - $120K", "$60K - $80K", "Unknown", "$120K +"]
        )

    st.markdown("---")

    col5, = st.columns(1)
    with col5:
        category_card = st.selectbox(
            "Categorical Card Selection",
            ["Blue", "Silver", "Gold", "Platinum"]
        )

    st.markdown("---")

    # --- BLOCK B: CONTINUOUS AND SCALAR DATA VALUATION SLIDERS ---
    st.subheader("🔢 Numerical Metric Metrix Parameters")
    col_1, col_2, col_3, col_4, col_5, col_6, col_7, col_8, col_9, col_10, col_11, col_12, col_13, col_14 = st.columns(14)
    with col_1:
        num_customer_age = st.slider("Bounded Slider Range (Int)", 26, 73, 46)
    with col_2:
        num_dependent_count = st.slider("Bounded Slider Range (Int)", 0, 5, 2)
    with col_3:
        num_months_on_book = st.slider("Bounded Slider Range (Int)", 13, 56, 35)
    with col_4:
        num_total_relationship_count = st.slider("Bounded Slider Range (Int)", 1, 6, 3)
    with col_5:
        num_months_inactive_12_mon = st.slider("Bounded Slider Range (Int)", 0, 6, 2)
    with col_6:
        num_contacts_count_12_mon = st.slider("Bounded Slider Range (Int)", 0, 6, 2)
    with col_7:
        num_credit_limit = st.number_input("Unbounded Number Input Range (Float)", min_value = 1438.3, max_value = 34516.000, step = 34516.000)
    with col_8:
        num_total_revolving_bal = st.number_input("Unbounded Number Input Range (Float)", min_value = 0.0, max_value = 2517.000, step = 1162.814061)
    with col_9:
        num_avg_open_to_buy = st.number_input("Unbounded Number Input Range (Float)", min_value = 3.0, max_value = 34516.000, step = 7469.139637)
    with col_10:
        num_total_amt_chng_q4_q1 = st.number_input("Unbounded Number Input Range (Float)", min_value = 0.0, max_value = 3.397, step = 0.759941)
    with col_11:
        num_total_trans_amt = st.number_input("Unbounded Number Input Range (Float)", min_value = 510.0, max_value = 18484.000, step = 4404.086304)
    with col_12:
        num_total_trans_ct = st.slider("Bounded Slider Range (Int)", 10, 139, 65)
    with col_13:
        num_total_ct_chng_q4_q1 = st.slider("Bounded Slider Range (Int)", 0, 3, 0)
    with col_14:
        num_avg_utilization_ratio = st.slider("Normalized Ratio Coefficient Range", 0.0, 0.999, 0.274894)

    # core cubmission element interface node
    execute_submission = st.form_submit_button("Submit Feature Vectors to Remote Host")

# NETWORK TRANSPORT & RENDERING RESPONSE LAYER
if execute_submission:
    # compile variables directly into JSON mapping targets matching Pydantic
    payload_map = {
        "Gender Category": category_gender,
        "Education Category": category_education,
        "Marital Category": category_marital_status,
        "Income Category": category_income_status,
        "Card Category": category_card,
        "Numerical Customer Age": int(num_customer_age),
        "Numerical Dependent Count": int(num_dependent_count),
        "Numerical Months on Book": int(num_months_on_book),
        "Numerical Total Relationship Count": int(num_total_relationship_count),
        "Numerical Months Inactive 12 Mon": int(num_months_inactive_12_mon),
        "Numerical Contacts Count 12 Mon": int(num_contacts_count_12_mon),
        "Numerical Credit Limit": float(num_credit_limit),
        "Numerical Total Revolving Bal": float(num_total_revolving_bal),
        "Numerical Avg Open to Buy": float(num_avg_open_to_buy),
        "Numerical Total Amt Chng Q4 Q1": float(num_total_amt_chng_q4_q1),
        "Numerical Total Trans Amt": float(num_total_trans_amt),
        "Numerical Total Trans CT": int(num_total_trans_ct),
        "Numerical Total CT Chng Q4 Q1": int(num_total_ct_chng_q4_q1),
        "Numerical Avg Utilization Ratio": float(num_avg_utilization_ratio)
    }

    with st.spinner("Serializing spatial object... Evaluating metrics down live socket arrays..."):
        try:
            # Post feature variables map directly to API path
            api_response = requests.post(BACKEND_API_URL, json = payload_map)

            if api_response.status_code == 200:
                inference_data = api_response.json()["prediction"]
                st.markdown("### 📊 Ingest Engine Diagnostic Readouts")
                # Conditional layout formatting block variations
                if inference_data["primary_class_label"] == "Class_Positive":
                    st.info(f"Target Classification Assignment: **{inference_data['primary_class_label']}**")
                    # Split output results cleanly across container column blocks
                    metrics_left, metrics_right = st.columns(2)
                    with metrics_left:
                        st.metric(
                            label = "Primary Target Class Confidence Match",
                            value = f"{inference_data['confidence_score_pct']}%"
                        )
                    with metrics_right:
                        st.metric(
                            label = "Secondary Counter-Weight Class Match",
                            value = f"{inference_data['alternate_score_pct']}%"
                        )
                else:
                    st.error(f"Target endpoint rejected data signature structures: {api_response.text}")
        except requests.exceptions.ConnectionError:
            st.error("🔴 Transport Loop Broken: Unable to route communication blacks to FastAPI. Confirm app runtime via shell script logs.")
            