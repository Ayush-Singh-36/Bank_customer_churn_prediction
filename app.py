# importing all the libraries and dependencies
import pickle as pk
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

app = FastAPI(title = "💳 Credit Card Churner", version = "1.0.0")

model_path = "model_artifacts.pkl"

try:
    with open(model_path, "rb") as f:
        ml_model = pk.load(f)
        print("✅ Production model_path loaded into system memory successfully!")
except FileNotFoundError:
    print("⚠️ Warning: model_path not found! Please run your training script first to generate it.")
    ml_model = None

# DATA SCHEMA CONTRACT
# CATEGORICAL FEATURE OPTIONS DISCOVERY
class GeneralizedFeatureVector(BaseModel):
    categorical_field_gender: Literal["F", "M"]
    categorical_field_educational_level: Literal["Graduate", "High School", "Unknown", "Uneducated", "College", "Post-Graduate", "Doctorate"]
    categorical_field_marital_status: Literal["Married", "Single", "Unknown", "Divorced"]
    categorical_field_card_category: Literal["Blue", "Silver", "Gold", "Platinum"]
    categorical_field_income_category: Literal["Less than $40K", "$40K - $60K", "$80K - $120K", "$60K - $80K", "Unknown", "$120K +"]
# NUMERICAL FEATURE BOUNDARY DISCOVERY
    numerical_field_customer_age: int = Field(ge = 26, le = 73, default = 46, description = "Age of the individual")
    numerical_field_dependent_count: int = Field(ge = 0, le = 5, default = 2, description = "No. of people dependent on the card holder")
    numerical_field_months_on_book: int = Field(ge = 13, le = 56, default = 35, description = "Period of relationship with bank")
    numerical_field_total_relationship_count: int = Field(ge = 1, le = 6, default = 3, description = "Total no. of products held by the customer")
    nummerical_field_months_inactive_12_mon: int = Field(ge = 0, le = 6, default = 2, description = "No. of months inactive in the last 12 months")
    numerical_field_contacts_count_12_mon: int = Field(ge = 0, le = 6, default = 2, description = "No. of contacts in the last 12 months")
    numerical_field_credit_limit: float = Field(ge = 1438.3, le = 34516.000, default = 8631.953698, description = "Credit limit on the credit card")
    numerical_field_total_revolving_bal: float = Field(ge = 0.0, le = 2517.000, default = 1162.814061, description = "total revolving balance on the credit card")
    numerical_field_avg_open_to_buy: int = Field(ge = 3, le = 34516, default = 7469, description = "open to buy credit line")
    numerical_field_total_amt_chng_q4_q1: float = Field(ge = 0, le = 3, default = 0.759941, description = "change in transaction amount")
    numerical_field_total_trans_amt: float = Field(ge = 510.0, le = 18484.000, default = 4404.086304, description = "total transaction amount")
    numerical_field_total_trans_ct: int = Field(ge = 10, le = 139, default = 65, description = "total transaction count")
    numerical_field_total_ct_chng_q4_q1: int = Field(ge = 0, le = 3, default = 0, description = "change in transaction count")
    numerical_field_avg_utilization_ratio: float = Field(ge = 0.0, le = 0.999, default = 0.274894, description = "average card utilization ratio")

# REAL LIVE PREDICTION ROUTE
@app.post("/predict")
def process_inference_pipeline(features: GeneralizedFeatureVector):
    if ml_model is None:
        raise HTTPException(status_code = 500, detail = "Inference engine offline: model.pkl missing")
    try:
            #  Preprocess: Convert categorical strings to match the numerical mapping from training
            gender_map = {"F": 0, "M": 1}
            educational_level_map = {"Graduate": 0, "High School": 1, "Unknown": 2, "Uneducated": 3, "College": 4, "Post-Graduate": 5, "Doctorate": 6}
            marital_status_map = {"Married": 0, "Single": 1, "Unknown": 2, "Divorced": 3}
            card_category_map = {"Blue": 0, "Silver": 1, "Gold": 2, "Platinum": 3}
            income_category_map = {"Less than $40K": 0, "$40K - $60K": 1, "$80K - $120K": 2, "$60K - $80K": 3, "Unknown": 4, "$120K +": 5}

            # encoding the feature categorical fields
            encoded_gender_map = gender_map[features.categorical_field_gender]
            encoded_educational_map = educational_level_map[features.categorical_field_educational_level]
            encoded_marital_status_map = marital_status_map[features.categorical_field_marital_status]
            encoded_card_category_map = card_category_map[features.categorical_field_card_category]
            encoded_income_category_map = income_category_map[features.categorical_field_income_category]

            # Build the exact 2D NumPy array vector your model expects
            input_vector = np.array([[
                 encoded_gender_map,
                 encoded_educational_map,
                 encoded_marital_status_map,
                 encoded_card_category_map,
                 encoded_income_category_map,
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
                 features.numerical_field_avg_utilization_ratio
            ]])

            # Run model inference using Scikit-Learn native functions
            prediction = ml_model.predict(input_vector)[0]
            probabilities = ml_model.predict_proba(input_vector)[0]

            target_probability = probabilities[1] * 100
            alternate_probability = probabilities[0] * 100

            return{
                 "status": "success",
                 "predictor": {
                      "primary_class_label": "Class_Positive" if prediction == 1 else "Class_negative",
                      "confidence_score_pct": round(target_probability, 2),
                      "alternate_score_pct": round(alternate_probability, 2)
                 }
            }
    except Exception as e:
         raise HTTPException(status_code = 500, detail = f"Pickle model execution fault: {str(e)}")
         