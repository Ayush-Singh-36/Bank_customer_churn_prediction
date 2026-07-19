# app.py
import pickle as pk
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

app = FastAPI(title="💳 Credit Card Churner Inference Core", version="1.0.0")

# ==========================================
# 1. SAFELY UNPACK PRODUCTION ARTIFACTS
# ==========================================
MODEL_PATH = "model_artifacts.pkl"

try:
    with open(MODEL_PATH, "rb") as file:
        loaded_content = pk.load(file)
        if isinstance(loaded_content, dict):
            ml_model = loaded_content.get("model") or loaded_content.get("classifier")
            if ml_model is None:
                ml_model = list(loaded_content.values())[0]
        else:
            ml_model = loaded_content
            
    print("✅ Production model loaded into system memory successfully.")
except FileNotFoundError:
    print(f"⚠️ Warning: {MODEL_PATH} not found! Please ensure your training artifact is placed in the workspace.")
    ml_model = None

# ==========================================
# 2. DATA SCHEMA CONTRACT (Pydantic Layer)
# ==========================================
class GeneralizedFeatureVector(BaseModel):
    categorical_field_gender: Literal["F", "M"]
    categorical_field_educational_level: Literal["Graduate", "High School", "Unknown", "Uneducated", "College", "Post-Graduate", "Doctorate"]
    categorical_field_marital_status: Literal["Married", "Single", "Unknown", "Divorced"]
    categorical_field_card_category: Literal["Blue", "Silver", "Gold", "Platinum"]
    categorical_field_income_category: Literal["Less than $40K", "$40K - $60K", "$80K - $120K", "$60K - $80K", "Unknown", "$120K +"]

    numerical_field_customer_age: int = Field(ge=26, le=73, default=46)
    numerical_field_dependent_count: int = Field(ge=0, le=5, default=2)
    numerical_field_months_on_book: int = Field(ge=13, le=56, default=35)
    numerical_field_total_relationship_count: int = Field(ge=1, le=6, default=3)
    nummerical_field_months_inactive_12_mon: int = Field(ge=0, le=6, default=2)
    numerical_field_contacts_count_12_mon: int = Field(ge=0, le=6, default=2)
    numerical_field_credit_limit: float = Field(ge=1438.3, le=34516.000, default=8631.95)
    numerical_field_total_revolving_bal: float = Field(ge=0.0, le=2517.000, default=1162.81)
    numerical_field_avg_open_to_buy: int = Field(ge=3, le=34516, default=7469)
    numerical_field_total_amt_chng_q4_q1: float = Field(ge=0.0, le=3.0, default=0.76)
    numerical_field_total_trans_amt: float = Field(ge=510.0, le=18484.000, default=4404.08)
    numerical_field_total_trans_ct: int = Field(ge=10, le=139, default=65)
    numerical_field_total_ct_chng_q4_q1: int = Field(ge=0, le=3, default=0)
    numerical_field_avg_utilization_ratio: float = Field(ge=0.0, le=0.999, default=0.27)

# ==========================================
# 3. REAL LIVE INFERENCE ROUTE
# ==========================================
@app.post("/predict")
def process_inference_pipeline(features: GeneralizedFeatureVector):
    if ml_model is None:
        raise HTTPException(status_code=500, detail="Inference engine offline: model artifact missing.")

    try:
        # --- ONE-HOT ENCODING EMULATION CHIPS ---
        # 1. Gender (2 values)
        g_f = 1 if features.categorical_field_gender == "F" else 0
        g_m = 1 if features.categorical_field_gender == "M" else 0

        # 2. Education Level (7 values)
        e_coll = 1 if features.categorical_field_educational_level == "College" else 0
        e_doc = 1 if features.categorical_field_educational_level == "Doctorate" else 0
        e_grad = 1 if features.categorical_field_educational_level == "Graduate" else 0
        e_hs = 1 if features.categorical_field_educational_level == "High School" else 0
        e_post = 1 if features.categorical_field_educational_level == "Post-Graduate" else 0
        e_uned = 1 if features.categorical_field_educational_level == "Uneducated" else 0
        e_unk = 1 if features.categorical_field_educational_level == "Unknown" else 0

        # 3. Marital Status (4 values)
        m_div = 1 if features.categorical_field_marital_status == "Divorced" else 0
        m_mar = 1 if features.categorical_field_marital_status == "Married" else 0
        m_sin = 1 if features.categorical_field_marital_status == "Single" else 0
        m_unk = 1 if features.categorical_field_marital_status == "Unknown" else 0

        # 4. Income Category (6 values)
        i_120k = 1 if features.categorical_field_income_category == "$120K +" else 0
        i_40k_60k = 1 if features.categorical_field_income_category == "$40K - $60K" else 0
        i_60k_80k = 1 if features.categorical_field_income_category == "$60K - $80K" else 0
        i_80k_120k = 1 if features.categorical_field_income_category == "$80K - $120K" else 0
        i_less_40k = 1 if features.categorical_field_income_category == "Less than $40K" else 0
        i_unk = 1 if features.categorical_field_income_category == "Unknown" else 0

        # 5. Card Category (4 values)
        c_blue = 1 if features.categorical_field_card_category == "Blue" else 0
        c_gold = 1 if features.categorical_field_card_category == "Gold" else 0
        c_plat = 1 if features.categorical_field_card_category == "Platinum" else 0
        c_silv = 1 if features.categorical_field_card_category == "Silver" else 0

        # --- CONSTRUCT EXACT 37-COLUMN INFRASTRUCTURE ---
        # Crucial: This layout tracks the exact alphabetical ordering alignment produced by pd.get_dummies()
        input_vector = np.array([[
            # Numerical features first
            features.numerical_field_customer_age,
            features.numerical_field_dependent_count,
            features.numerical_field_months_on_book,
            features.numerical_field_total_relationship_count,
            features.nummerical_field_months_inactive_12_mon,
            features.numerical_field_contacts_count_12_mon,
            features.numerical_field_credit_limit,
            features.numerical_field_total_revolving_bal,
            features.numerical_field_avg_open_to_buy,
            features.numerical_field_total_amt_chng_q4_q1,
            features.numerical_field_total_trans_amt,
            features.numerical_field_total_trans_ct,
            features.numerical_field_total_ct_chng_q4_q1,
            features.numerical_field_avg_utilization_ratio,
            
            # One-hot encoded chunks
            g_f, g_m,
            e_coll, e_doc, e_grad, e_hs, e_post, e_uned, e_unk,
            m_div, m_mar, m_sin, m_unk,
            i_120k, i_40k_60k, i_60k_80k, i_80k_120k, i_less_40k, i_unk,
            c_blue, c_gold, c_plat, c_silv
        ]])

        # Execute Estimator Core Functions
        prediction = ml_model.predict(input_vector)[0]
        probabilities = ml_model.predict_proba(input_vector)[0]

        target_probability = probabilities[1] * 100
        alternate_probability = probabilities[0] * 100

        return {
            "status": "success",
            "prediction": {
                "primary_class_label": "Class_Positive" if prediction == 1 else "Class_Negative",
                "confidence_score_pct": round(target_probability, 2),
                "alternate_score_pct": round(alternate_probability, 2)
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pickle model execution fault: {str(e)}")