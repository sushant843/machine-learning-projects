# Bank Customer Churn Intelligence Platform

*Understand customer behavior. Predict churn risk. Make informed decisions.*

An interactive **Streamlit** analytics and risk-scoring application built around a pre-trained, leak-free **XGBoost** classification pipeline (`models/churn_pipeline.joblib`). The platform enables retention teams to explore historical bank churn patterns, estimate individual customer churn probability with local SHAP explanations, and score uploaded customer CSVs in batch.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Screenshots](#screenshots)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation Instructions](#installation-instructions)
- [Local Execution](#local-execution)
- [Model Artifact Requirements](#model-artifact-requirements)
- [CSV Input Schema](#csv-input-schema)
- [Model Performance Metrics (Documented)](#model-performance-metrics-documented)
- [Streamlit Community Cloud Deployment](#streamlit-community-cloud-deployment)
- [Limitations and Responsible-Use Notes](#limitations-and-responsible-use-notes)

---

## Project Overview

In retail banking, retaining an existing customer is substantially more cost-effective than acquiring a new one. In the demonstration dataset (`data/Churn_Modelling.csv`, `10,000` records), `79.63%` of customers are retained (`Exited = 0`) and `20.37%` churned (`Exited = 1`), creating a `3.91 : 1` class imbalance.

This repository separates **model development** ([`main.ipynb`](main.ipynb)) from **application delivery** ([`app.py`](app.py) and `pages/`):

- The application **never retrains** the model or alters `models/churn_pipeline.joblib` or `models/model_config.json`.
- All input scaling and categorical encoding are performed internally by the persisted scikit-learn `ColumnTransformer` + `XGBClassifier` pipeline.
- Classification decisions use the threshold (`0.41`) loaded dynamically from [`models/model_config.json`](models/model_config.json).

---

## Features

1. **Platform Home (`app.py`)**
   - Minimal banking analytics overview, navigation links to the three core tools, documented test evaluation summary, and expected 10-feature input schema reference.
2. **Executive Dashboard (`pages/1_Executive_Dashboard.py`)**
   - Dynamic KPI cards (`Total Customers`, `Retained Customers`, `Churned Customers`, `Overall Churn Rate`).
   - Interactive Plotly visualizations for overall churn distribution, geographic volume & churn rates, age-band distribution & churn rates (`18–29`, `30–39`, `40–49`, `50–59`, `60+`), and churn by `NumOfProducts`, `IsActiveMember`, and `HasCrCard`.
   - Multi-dimensional sidebar filters (`Geography`, `Gender`, `Age Range`, `NumOfProducts`, `IsActiveMember`) with graceful handling of empty filter selections.
3. **Individual Customer Prediction (`pages/2_Customer_Prediction.py`)**
   - Structured 10-feature customer input form (**Personal Information** & **Banking Information**) with validation and **Reset to Defaults**.
   - Model-estimated churn probability, progress bar visualization, predicted class (`0`/`1`), and `High Risk` / `Low Risk` classification against the configured threshold (`41%`).
   - Optional local **SHAP** explanation highlighting features pushing predicted churn risk higher or lower (prediction continues to work even if SHAP is unavailable).
4. **Customer Risk Explorer (`pages/3_Customer_Risk_Explorer.py`)**
   - Batch CSV upload with strict schema, type, missing-value, range, and binary checks—reporting invalid rows explicitly without silently discarding or modifying records.
   - Vectorized batch scoring appending `Churn_Probability`, `Predicted_Exited`, and `Risk_Level` while preserving original columns (including optional `CustomerId` or `Surname`).
   - Summary KPIs, interactive filtering (`High Risk` / `Low Risk`), text search, sorting (descending risk by default), and one-click CSV download.

---

## Screenshots

Save rendered application screenshots in [`assets/`](assets/) when capturing documentation visuals for your repository:

- **Executive Dashboard (`assets/executive_dashboard.png`):** Dynamic KPIs, geographic churn comparison, age-group rates, and product/activity breakdowns.
- **Individual Customer Prediction (`assets/customer_prediction.png`):** 10-feature customer form, churn probability card, risk badge, and local SHAP attribution chart.
- **Customer Risk Explorer (`assets/customer_risk_explorer.png`):** CSV upload validation, batch KPIs, filterable risk table, and CSV export.

---

## Technology Stack

- **UI & Visualization:** `streamlit` (`1.67.0`), `plotly` (`7.2.0`)
- **Data Processing:** `pandas` (`3.0.3`), `numpy` (`2.5.1`)
- **Model Inference & Serialization:** `scikit-learn` (`1.9.0`), `xgboost` (`3.3.0`), `joblib` (`1.5.3`)
- **Explainability (Optional):** `shap` (`0.54.1`)

---

## Project Structure

```text
customer_churn_prediction/
├── .streamlit/
│   └── config.toml                     # Light minimal theme configuration
├── assets/                             # Static assets / future screenshot folder
├── data/
│   └── Churn_Modelling.csv             # Demonstration dataset (10,000 rows × 14 columns)
├── models/
│   ├── churn_pipeline.joblib           # Persisted preprocessing + XGBoost pipeline
│   └── model_config.json               # Threshold (0.41), feature schema, params & metrics
├── pages/
│   ├── 1_Executive_Dashboard.py        # Historical churn analytics dashboard
│   ├── 2_Customer_Prediction.py        # Single-customer scoring + local SHAP explanation
│   └── 3_Customer_Risk_Explorer.py     # Batch CSV validation, scoring & export
├── src/
│   ├── __init__.py
│   ├── analytics.py                    # Dashboard KPI & segment aggregations
│   ├── explainability.py               # Optional local SHAP TreeExplainer module
│   ├── predictor.py                    # Cached model/config loader & inference helpers
│   ├── utils.py                        # Shared paths, minimal theme & Plotly layout helpers
│   └── validation.py                   # Schema, numeric, binary, and categorical checks
├── .gitignore
├── app.py                              # Main Streamlit entry point
├── main.ipynb                          # Offline ML training, tuning, SHAP & export record
├── notes.py                            # Majority-class baseline accuracy note (79.63%)
├── README.md                           # Project documentation
└── requirements.txt                    # Deployment dependencies pinned for pipeline safety
```

---

## Installation Instructions

1. Navigate into the project directory:
   ```bash
   cd customer_churn_prediction
   ```
2. Create and activate a Python virtual environment (Python `3.13` recommended to match the saved model artifacts):

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install application dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Local Execution

From inside `customer_churn_prediction/`:

```bash
streamlit run app.py
```

Streamlit will start a local server (typically `http://localhost:8501`) with sidebar navigation across **Executive Dashboard**, **Customer Prediction**, and **Customer Risk Explorer**.

---

## Model Artifact Requirements

The Streamlit app requires both files inside `models/`:

- [`models/churn_pipeline.joblib`](models/churn_pipeline.joblib) — Full scikit-learn `Pipeline` (`ColumnTransformer` preprocessor + tuned `XGBClassifier`).
- [`models/model_config.json`](models/model_config.json) — Stores `feature_columns`, `selected_threshold` (`0.41`), tuned hyperparameters, and documented evaluation metrics.

**Important Compatibility Notes:**
- Do **not** separately scale or one-hot encode customer inputs before calling `predict_proba`; pass raw 10-column DataFrames directly into `churn_pipeline.joblib`.
- Keep `scikit-learn==1.9.0`, `xgboost==3.3.0`, `numpy==2.5.1`, `pandas==3.0.3`, and `joblib==1.5.3` aligned with [`requirements.txt`](requirements.txt) to prevent pickle/serialization incompatibilities when loading `churn_pipeline.joblib`.
- Both model files (`~1.04 MB` combined) and `data/Churn_Modelling.csv` (`~669 KB`) are kept tracked in Git (not excluded in `.gitignore`) so cloud deployments have direct access without external object storage. If you choose to exclude them in a larger setup, host them in remote storage and download them into `models/` and `data/` before starting Streamlit.

---

## CSV Input Schema

Uploaded CSV files in **Customer Risk Explorer** must include these **10 required columns**:

| Column | Type | Accepted Values / Notes |
| :--- | :--- | :--- |
| `CreditScore` | Numeric | Finite number in `[1, 1000]` |
| `Geography` | Categorical (Text) | Known categories: `France`, `Germany`, `Spain` (unseen categories trigger a warning and are handled safely by `OneHotEncoder(handle_unknown="ignore")`) |
| `Gender` | Categorical (Text) | Known categories: `Female`, `Male` |
| `Age` | Numeric | Finite number in `[18, 120]` |
| `Tenure` | Numeric | Finite number in `[0, 100]` |
| `Balance` | Numeric | Non-negative finite number |
| `NumOfProducts` | Numeric | Finite number in `[1, 50]` |
| `HasCrCard` | Binary | Strictly `0` or `1` |
| `IsActiveMember` | Binary | Strictly `0` or `1` |
| `EstimatedSalary` | Numeric | Non-negative finite number |

- **Optional Columns:** `CustomerId`, `Surname`, `RowNumber`, and `Exited` are **not required**. If present, `CustomerId` and other columns are preserved in the displayed and downloaded output tables (`Churn_Probability`, `Predicted_Exited`, `Risk_Level`), while identifier columns and `Exited` are never passed into the model.

---

## Model Performance Metrics (Documented)

The metrics below come from the documented offline pipeline evaluation recorded in [`main.ipynb`](main.ipynb) and [`models/model_config.json`](models/model_config.json) (not recalculated inside the web app):

- **Winning Algorithm:** `XGBoost (Class-Weighted)` (`n_estimators=683`, `max_depth=4`, `learning_rate=0.01724`, `scale_pos_weight=1.7336`)
- **Dataset Split:** `8,000` training rows (5-fold `StratifiedKFold` CV) / `2,000` untouched holdout test rows (`1,593` Retained, `407` Churned)
- **Selected Threshold:** `0.41` (chosen strictly on out-of-fold training probabilities by maximizing F1-score)

| Metric | Value (`t = 0.41`, Untouched Test Set) |
| :--- | :---: |
| **Test ROC-AUC** | `0.8707` |
| **Test PR-AUC** | `0.7189` |
| **Test F1-Score** | `0.6289` |
| **Test Precision** | `0.5939` |
| **Test Recall** | `0.6683` |
| **Test Accuracy** | `0.8395` |

**Test Confusion Matrix (`t = 0.41`):** `TN = 1,407`, `FP = 186`, `FN = 135`, `TP = 272`.

---

## Streamlit Community Cloud Deployment

> **Status:** Prepared for deployment; not yet deployed to a live cloud URL.

To deploy on **Streamlit Community Cloud**:

1. Push the `customer_churn_prediction/` folder (or parent repository containing it) to a GitHub repository, ensuring `app.py`, `pages/`, `src/`, `models/churn_pipeline.joblib`, `models/model_config.json`, `data/Churn_Modelling.csv`, and `requirements.txt` are committed.
2. Sign in to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your GitHub repository and branch.
4. Set **Main file path** to `app.py` (if `customer_churn_prediction/` is the repo root) or `customer_churn_prediction/app.py` (if deploying from the parent repository root, keeping `requirements.txt` accessible at the deployment root or configuring the app working folder accordingly).
5. In **Advanced settings**, select Python `3.13` to match the serialized pipeline dependencies in `requirements.txt`.
6. Click **Deploy** and verify all three pages (`Executive Dashboard`, `Customer Prediction`, `Customer Risk Explorer`) load without errors.

---

## Limitations and Responsible-Use Notes

- **Demonstration Data Only:** `data/Churn_Modelling.csv` is an offline historical demonstration dataset. The application is not connected to live banking infrastructure, and uploaded CSVs remain local to your active Streamlit session.
- **Probabilistic Estimates, Not Guarantees:** Predicted churn probabilities reflect statistical patterns learned from historical records (`scale_pos_weight = 1.7336` increases sensitivity to minority-class churners) and are not deterministic predictions of individual customer behavior.
- **Non-Causal Explanations:** Dashboard trends and local SHAP feature attributions describe **how the model evaluates features**, not causal drivers of customer churn.
- **Threshold Business Trade-Off:** The default threshold (`0.41`) balances Precision and Recall via F1-score optimization on training folds; real-world deployment decisions should consider retention outreach cost vs. customer lifetime value.
