# 💳 Bank Customer Churn Prediction & Inference System

An end-to-end Machine Learning deployment pipeline that predicts bank customer attrition. The project features a model trained via Gaussian Naive Bayes, wrapped in a high-performance **FastAPI** backend, and served through an interactive **Streamlit** frontend interface. The entire ecosystem is containerized using **Docker** for single-command replication.

![Application Preview](assets/app_preview.png)

---

## 🛠️ Tech Stack & Architecture
*   **Model Core:** Python, Jupyter Notebooks, Scikit-Learn (GaussianNB), Pandas, NumPy.
*   **Backend Engineering:** FastAPI, Pydantic (Data Contract Enforcements), Uvicorn.
*   **Frontend UI:** Streamlit, Requests API Engine.
*   **Containerization:** Docker, Docker Compose.

---

## 📈 Model Performance & Validation Metrics

During evaluation on the test split ($2,026$ samples), the trained **Gaussian Naive Bayes** classifier achieved an overall baseline accuracy of **88%**. Below is the structured breakdown from the production classification report:

| Target Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Attrited Customer** (Churn) | 0.61 | 0.60 | 0.61 | 325 |
| **Existing Customer** (Loyal) | 0.92 | 0.93 | 0.93 | 1,701 |
| | | | | |
| **Overall Accuracy** | — | — | **0.88** | **2,026** |
| **Macro Average** | 0.77 | 0.76 | 0.77 | 2,026 |
| **Weighted Average** | 0.87 | 0.88 | 0.87 | 2,026 |

---

## 📂 Directory Structure

```text
BANK_CUSTOMER_CHURN_PREDICTION/
├── .venv/                  # Local isolated Python environment
├── assets/                 # Graphics and documentation visual objects
│   └── app_preview.png    # Dashboard preview screenshot
├── data/                   # Raw/Processed source data storage directory
├── app.py                  # FastAPI high-performance production inference script
├── docker-compose.yml      # Orchestration metadata for multi-container apps
├── Dockerfile.backend      # Directives to build the FastAPI engine environment
├── Dockerfile.frontend     # Directives to build the Streamlit UI environment
├── frontend.py             # Streamlit graphical application script
├── LICENSE                 # Repository open-source permissions file
├── model_artifacts.pkl     # Frozen model weights & architecture state binary
├── naive_bayes.ipynb       # Research, EDA, and Model training pipeline
├── README.md               # System architectural documentation
├── requirements.txt        # Universal workspace dependency contract
└── start.sh                # Linux environment multi-service ignition utility
⚙️ Microservices Breakdown
1. Research & Training (naive_bayes.ipynb)
Handles Exploratory Data Analysis (EDA), addresses categorical column handling via manual dummy/one-hot transformations (pd.get_dummies()), trains the GaussianNB classifier, and exports the final matrix configuration and weights to model_artifacts.pkl.

2. Inference Engine Backend (app.py)
A robust FastAPI microservice. It consumes client JSON payloads, verifies them using strict Pydantic boundaries, stretches incoming arrays into the 37-column alphabetical matrix shape required by the Naive Bayes artifact, and computes probabilities.

3. Client Frontend UI (frontend.py)
An intuitive Streamlit workspace form. It accepts customer attributes via dropdown selectors and sliders, maps variables seamlessly into API-compliant payload structures, fires requests to the backend engine, and renders diagnostic charts.

🚀 Deployment Instructions
Method A: Single-Command Docker Orchestration (Recommended)
Ensure you have Docker and Docker Compose installed on your host machine, then run:

Bash
docker compose up --build
FastAPI Backend Core: Accessible at http://localhost:8000 (Interactive docs at /docs)

Streamlit Interactive App: Accessible at http://localhost:8501

Method B: Native Python Environment Execution
If you prefer running the application outside of Docker inside your virtual environment:

Activate Environment & Install Dependencies:

Bash
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
Launch the FastAPI Core:

Bash
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
Launch the Streamlit App (Open a separate terminal):

Bash
streamlit run frontend.py --server.port 8501
🧪 API Contract Schema Specifications
Requests sent to the /predict POST endpoint must strictly conform to the expected format. The system intercepts payloads out of bounds and returns standard 422 Unprocessable Entity responses.

Sample JSON Request Payload
JSON
{
  "categorical_field_gender": "F",
  "categorical_field_educational_level": "Graduate",
  "categorical_field_marital_status": "Married",
  "categorical_field_card_category": "Blue",
  "categorical_field_income_category": "Less than $40K",
  "numerical_field_customer_age": 46,
  "numerical_field_dependent_count": 2,
  "numerical_field_months_on_book": 35,
  "numerical_field_total_relationship_count": 3,
  "nummerical_field_months_inactive_12_mon": 2,
  "numerical_field_contacts_count_12_mon": 2,
  "numerical_field_credit_limit": 8631.95,
  "numerical_field_total_revolving_bal": 1162.81,
  "numerical_field_avg_open_to_buy": 7469,
  "numerical_field_total_amt_chng_q4_q1": 0.76,
  "numerical_field_total_trans_amt": 4404.08,
  "numerical_field_total_trans_ct": 65,
  "numerical_field_total_ct_chng_q4_q1": 0,
  "numerical_field_avg_utilization_ratio": 0.27
}

