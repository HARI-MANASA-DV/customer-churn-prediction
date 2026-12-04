# Customer Churn Prediction

## Project Overview

Customer churn is a major challenge for subscription-based businesses. This project uses machine learning to identify customers who are likely to discontinue their services.

This end-to-end machine learning project covers data inspection, cleaning, exploratory data analysis, preprocessing, model training, evaluation, decision threshold tuning, model explainability, API development, frontend integration, Docker containerization, and cloud deployment.

## Live Demo

- **Frontend Application:** [Customer Churn Prediction](https://customer-churn-prediction-1-as24.onrender.com)
- **Backend API:** [Customer Churn Prediction API](https://customer-churn-prediction-vf9a.onrender.com)
- **Interactive API Documentation:** [Swagger UI](https://customer-churn-prediction-vf9a.onrender.com/docs)

The frontend allows users to enter customer details and receive churn predictions with churn probability and decision threshold information.

*Note: The application is hosted on Render's free tier. The first request after inactivity may take some time while the service starts.*

## Objectives

- Analyze customer data to identify churn patterns.
- Build and compare machine learning classification models.
- Improve churn detection using decision threshold tuning.
- Interpret model predictions using SHAP.
- Develop a REST API using FastAPI.
- Build a web-based frontend for customer churn prediction.
- Containerize the application using Docker.
- Deploy the application on Render.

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
- **Frontend:** HTML, CSS, JavaScript
- **Model Serialization:** Joblib
- **Containerization:** Docker
- **Cloud Deployment:** Render
- **Version Control:** Git, GitHub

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
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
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
- Replaced missing values with zero because the affected customers had zero tenure.
- Checked for duplicate records.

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

The threshold was selected using validation data, and final performance was measured on a separate held-out test dataset.

**Model Performance Comparison**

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

These visualizations help interpret how different customer attributes contribute to model predictions.

### 7. API Development

Developed a REST API using FastAPI to serve customer churn predictions.

**API Endpoints**

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API health check |
| POST | `/predict` | Predict customer churn |

The prediction endpoint accepts customer information and returns:

- Churn prediction (0 or 1)
- Churn result (Yes/No)
- Churn probability
- Decision threshold

Interactive API documentation is available through Swagger UI:

[https://customer-churn-prediction-vf9a.onrender.com/docs](https://customer-churn-prediction-vf9a.onrender.com/docs)

### 8. Frontend Development

Developed a responsive web interface using HTML, CSS, and JavaScript.

**Frontend functionality includes:**

- Customer information input form.
- Integration with the FastAPI prediction endpoint.
- Display of churn prediction results.
- Churn probability visualization.
- Loading indicators and error handling.

### 9. Docker Containerization and Deployment

- Created a Docker image to package the API application, dependencies, and trained model.
- Exposed port `8000` for the API.
- Built and tested the Docker container locally.
- Deployed the backend as a Render Web Service.
- Deployed the frontend separately as a Render Static Site.
- Integrated the frontend with the deployed backend API.

**Build the Docker image**

```bash
docker build -t customer-churn-api .
```

**Run the Docker container**

```bash
docker run -d -p 8000:8000 --name customer-churn-container customer-churn-api
```

Access the local API documentation:

`http://localhost:8000/docs`

## How to Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/HARI-MANASA-DV/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Create and Activate a Virtual Environment

For Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the API

```bash
python -m uvicorn app.main:app --reload
```

Open the API documentation:

`http://localhost:8000/docs`

### 5. Open the Frontend

Open `frontend/index.html` in your web browser.

The frontend currently connects to the deployed Render backend API.

## Key Results

- Developed an end-to-end customer churn prediction pipeline using Python and Scikit-learn.
- Compared Logistic Regression and Random Forest classification models.
- Achieved 84.21% ROC-AUC on the held-out test dataset.
- Improved churn recall from 55.88% to 68.72% through decision threshold tuning.
- Applied SHAP for model interpretability.
- Developed a REST API using FastAPI.
- Built a responsive frontend using HTML, CSS, and JavaScript.
- Containerized the API using Docker.
- Deployed the frontend and backend on Render.

## Future Improvements

- Experiment with additional classification algorithms.
- Perform more extensive hyperparameter optimization.
- Monitor model performance on new customer data.
- Add automated testing and continuous integration.
- Improve frontend functionality and user experience.
- Implement production-grade security and monitoring.

## Author

**GitHub:** [HARI-MANASA-DV](https://github.com/HARI-MANASA-DV)

