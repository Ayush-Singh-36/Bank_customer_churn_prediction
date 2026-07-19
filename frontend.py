import os
import streamlit as st
import requests

st.set_page_config(
    page_title = "📊 Generalized Model Analytics Port",
    layout = "wide"
)

BACKEND_API_URL = os.getenv("BACKEND_API_URL", "http://ml_backend:8000/predict")

st.title("Generalized Machine Learning Core Dashboard")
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
    col_1, col_2, col_3, col_4 = st.columns(4)
    with col_1:
        num_customer_age = st.slider("Bounded Slider Range (Int)", 26, 73, 46, key = "slider_bounded_1")
    with col_2:
        num_dependent_count = st.slider("Bounded Slider Range (Int)", 0, 5, 2, key = "slider_bounded_2")
    with col_3:
        num_months_on_book = st.slider("Bounded Slider Range (Int)", 13, 56, 35, key = "slider_bounded_3")
    with col_4:
        num_total_relationship_count = st.slider("Bounded Slider Range (Int)", 1, 6, 3, key = "slider_bounded_4")
    col_5, col_6, col_7, col_8 = st.columns(4)
    with col_5:
        num_months_inactive_12_mon = st.slider("Bounded Slider Range (Int)", 0, 6, 2, key = "slider_bounded_5")
    with col_6:
        num_contacts_count_12_mon = st.slider("Bounded Slider Range (Int)", 0, 6, 2, key = "slider_bounded_6")
    with col_7:
        num_credit_limit = st.number_input("Unbounded Number Input Range (Float)", min_value = 1438.3, max_value = 34516.000, step = 34516.000, key = "slider_bounded_7")
    with col_8:
        num_total_revolving_bal = st.number_input("Unbounded Number Input Range (Float)", min_value = 0.0, max_value = 2517.000, step = 1162.814061, key = "slider_bounded_8")
    col_9, col_10, col_11, col_12 = st.columns(4)
    with col_9:
        num_avg_open_to_buy = st.number_input("Unbounded Number Input Range (Float)", min_value = 3.0, max_value = 34516.000, step = 7469.139637, key = "slider_bounded_9")
    with col_10:
        num_total_amt_chng_q4_q1 = st.number_input("Unbounded Number Input Range (Float)", min_value = 0.0, max_value = 3.397, step = 0.759941, key = "slider_bounded_10")
    with col_11:
        num_total_trans_amt = st.number_input("Unbounded Number Input Range (Float)", min_value = 510.0, max_value = 18484.000, step = 4404.086304, key = "slider_bounded_11")
    with col_12:
        num_total_trans_ct = st.slider("Bounded Slider Range (Int)", 10, 139, 65, key = "slider_bounded_12")
    col_13, col_14 = st.columns(2)
    with col_13:
        num_total_ct_chng_q4_q1 = st.slider("Bounded Slider Range (Int)", 0, 3, 0, key = "slider_bounded_13")
    with col_14:
        num_avg_utilization_ratio = st.slider("Normalized Ratio Coefficient Range", 0.0, 0.999, 0.274894, key = "slider_bounded_14")

    # core cubmission element interface node
    execute_submission = st.form_submit_button("Submit Feature Vectors to Remote Host")

# NETWORK TRANSPORT & RENDERING RESPONSE LAYER
# NETWORK TRANSPORT & RENDERING RESPONSE LAYER
if execute_submission:
    # Compile variables directly into JSON mapping targets matching Pydantic EXACTLY
    payload_map = {
        # Categorical fields (Fixed to match your FastAPI error layout)
        "categorical_field_gender": "F" if category_gender == "Female" else "M",
        "categorical_field_educational_level": category_education,
        "categorical_field_marital_status": category_marital_status,
        "categorical_field_income_category": category_income_status,
        "categorical_field_card_category": category_card,
        
        # Numerical fields (Standardized to matching snake_case model inputs)
        "numerical_customer_age": int(num_customer_age),
        "numerical_dependent_count": int(num_dependent_count),
        "numerical_months_on_book": int(num_months_on_book),
        "numerical_total_relationship_count": int(num_total_relationship_count),
        "numerical_months_inactive_12_mon": int(num_months_inactive_12_mon),
        "numerical_contacts_count_12_mon": int(num_contacts_count_12_mon),
        "numerical_credit_limit": float(num_credit_limit),
        "numerical_total_revolving_bal": float(num_total_revolving_bal),
        "numerical_avg_open_to_buy": float(num_avg_open_to_buy),
        "numerical_total_amt_chng_q4_q1": float(num_total_amt_chng_q4_q1),
        "numerical_total_trans_amt": float(num_total_trans_amt),
        "numerical_total_trans_ct": int(num_total_trans_ct),
        "numerical_total_ct_chng_q4_q1": int(num_total_ct_chng_q4_q1),
        "numerical_avg_utilization_ratio": float(num_avg_utilization_ratio)
    }

    with st.spinner("Serializing spatial object... Evaluating metrics down live socket arrays..."):
        try:
            # Post feature variables map directly to API path
            api_response = requests.post(BACKEND_API_URL, json = payload_map)

            st.markdown("### 📊 Ingest Engine Diagnostic Readouts")

            if api_response.status_code == 200:
                response_json = api_response.json()
                
                # Check if 'prediction' wrapper exists in response
                if "prediction" in response_json:
                    inference_data = response_json["prediction"]
                    
                    # DYNAMIC FIX: Extract whatever label the backend sent back
                    predicted_label = inference_data.get("primary_class_label", "Unknown Class")
                    
                    st.success(f"Target Classification Assignment: **{predicted_label}**")
                    
                    # Split output results cleanly across container column blocks
                    metrics_left, metrics_right = st.columns(2)
                    with metrics_left:
                        st.metric(
                            label = "Primary Target Class Confidence Match",
                            value = f"{inference_data.get('confidence_score_pct', 0)}%"
                        )
                    with metrics_right:
                        st.metric(
                            label = "Secondary Counter-Weight Class Match",
                            value = f"{inference_data.get('alternate_score_pct', 0)}%"
                        )
                else:
                    st.warning("API returned 200, but formatting structure is missing 'prediction' key.")
                    st.json(response_json)
            
            elif api_response.status_code == 422:
                st.error("❌ Data Validation Error (422 Unprocessable Entity)")
                st.info("FastAPI rejected the request field names. Check your Pydantic model vs frontend keys:")
                st.json(api_response.json())
            else:
                st.error(f"Backend returned status code: {api_response.status_code}")
                st.code(api_response.text)

        except requests.exceptions.ConnectionError:
            st.error("🔴 Transport Loop Broken: Unable to route communication blocks to FastAPI. Confirm app runtime via shell script logs.")