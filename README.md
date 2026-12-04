# Customer Churn Prediction

## Project Overview

Customer churn is a major challenge for subscription-based businesses. This project uses machine learning to identify customers who are likely to discontinue their services.

The project follows an end-to-end machine learning workflow, including data inspection, cleaning, exploratory data analysis, preprocessing, model training, evaluation, decision threshold tuning, model explainability, API development, and Docker deployment.

## Objectives

- Analyze customer data to identify churn patterns.
- Build and compare machine learning classification models.
- Improve churn detection using decision threshold tuning.
- Interpret model predictions using SHAP.
- Deploy the trained model through a FastAPI application.
- Containerize the application using Docker.

## Dataset

**Dataset:** IBM Telco Customer Churn

- Records: 7,043 customers
- Original columns: 21 (including `customerID` and `Churn`)
- Model input features: 19
- Target variable: `Churn`
- Target classes: Yes and No

The dataset contains customer demographics, subscribed services, contract details, payment methods, tenure, and billing information.

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Explainability:** SHAP
- **API Development:** FastAPI, Uvicorn
- **Model Serialization:** Joblib
- **Containerization:** Docker

## Project Structure

```text
customer-churn-prediction/
│
├── app/
│   ├── __init__.py
│   └── main.py
│
├── data/
│   ├── Telco-Customer-Churn.csv
│   ├── cleaned_churn_data.csv
│   ├── train.csv
│   └── test.csv
│
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── logistic_regression_tuned.pkl
│   ├── decision_threshold.json
│   └── model_comparison.csv
│
├── notebooks/
│
├── src/
│   ├── inspect_data.py
│   ├── check_data_quality.py
│   ├── clean_data.py
│   ├── eda.py
│   ├── split_data.py
│   ├── train_model.py
│   ├── tune_threshold.py
│   └── explain_model.py
│
├── visualizations/
│   ├── churn_distribution.png
│   ├── tenure_by_churn.png
│   ├── churn_by_contract.png
│   ├── shap_summary.png
│   └── shap_feature_importance.png
│
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

## Project Workflow

### 1. Data Inspection and Cleaning

- Inspected dataset structure, data types, and missing values.
- Converted `TotalCharges` into numeric format.
- Identified 11 missing values in `TotalCharges`.
- Replaced the missing values with zero because the affected customers had zero tenure.
- Checked for and removed duplicate records.

### 2. Exploratory Data Analysis (EDA)

Analyzed customer churn distribution, tenure, and contract types using Pandas, Matplotlib, and Seaborn.

**Key findings:**

- Overall churn rate: approximately 26.54%.
- Average tenure of customers who churned: 17.98 months.
- Average tenure of customers who stayed: 37.57 months.
- Month-to-month contracts had a churn rate of 42.71%.
- Two-year contracts had a churn rate of 2.83%.

### 3. Data Preprocessing

- Removed the `customerID` column.
- Encoded the target variable (`No = 0`, `Yes = 1`).
- Applied `StandardScaler` to numerical features.
- Applied `OneHotEncoder` to categorical features.
- Used stratified train-test splitting with an 80:20 ratio.
- Used a preprocessing pipeline to ensure consistent transformations.

### 4. Model Training and Comparison

Trained and evaluated two classification algorithms:

- Logistic Regression
- Random Forest

Logistic Regression performed better across the evaluated baseline metrics and was selected for further optimization.

### 5. Decision Threshold Tuning

The default classification threshold of 0.50 was adjusted to 0.38 to improve churn detection.

The threshold of 0.38 was selected using validation data, and the final performance was measured on a separate held-out test dataset.

**Model performance comparison:**

| Metric | Baseline (0.50) | Tuned (0.38) |
|---|---:|---:|
| Accuracy | 80.55% | 77.36% |
| Precision | 65.72% | 55.99% |
| Recall | 55.88% | 68.72% |
| F1-score | 60.40% | 61.70% |
| ROC-AUC | 84.21% | 84.21% |

The tuned threshold improved recall, allowing the model to identify more customers likely to churn, at the cost of increased false positives.

This trade-off can be useful in customer retention scenarios where identifying more potentially churning customers is important.

### 6. Model Explainability

Used SHAP (SHapley Additive exPlanations) with the tuned Logistic Regression model to understand feature contributions to predictions.

Generated visualizations:

- SHAP summary plot
- SHAP feature importance plot

These visualizations help interpret how different customer attributes contribute to the model's predictions.

### 7. API Development

Developed a REST API using FastAPI to serve customer churn predictions.

**API Endpoints:**

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API health check |
| POST | `/predict` | Predict customer churn |

The prediction endpoint accepts customer information and returns:

- Churn prediction (0 or 1)
- Churn result (Yes/No)
- Churn probability
- Decision threshold

Interactive API documentation is available through Swagger UI at:

`http://localhost:8000/docs`

### 8. Docker Deployment

Created a Docker image to package the API application, dependencies, and trained model.

The container exposes port `8000`.

**Build the Docker image:**

```bash
docker build -t customer-churn-api .
```

**Run the Docker container:**

```bash
docker run -d -p 8000:8000 --name customer-churn-container customer-churn-api
```

Access the API documentation:

`http://localhost:8000/docs`

The API was successfully tested inside the running Docker container.

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/HARI-MANASA-DV/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Create and activate a virtual environment

For Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the API

```bash
python -m uvicorn app.main:app --reload
```

Open the following URL to access the interactive API documentation:

`http://localhost:8000/docs`

## Key Results

- Developed an end-to-end customer churn prediction pipeline using Python and Scikit-learn.
- Compared Logistic Regression and Random Forest classification models.
- Achieved 84.21% ROC-AUC on the held-out test dataset.
- Improved churn recall from 55.88% to 68.72% through decision threshold tuning.
- Applied SHAP for model interpretability.
- Developed a REST API using FastAPI.
- Successfully containerized and tested the API using Docker.

## Future Improvements

- Experiment with additional classification algorithms.
- Perform more extensive hyperparameter optimization.
- Monitor model performance on new customer data.
- Add automated testing and continuous integration.
- Deploy the API to a cloud platform.
