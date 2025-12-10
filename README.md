# 10 Academy - Week 3: Insurance Analytics & Model Interpretability

## 🎯 Project Overview
This project focuses on building a professional, auditable data science pipeline for insurance analytics. We perform deep Exploratory Data Analysis (EDA), apply statistical thinking to uncover actionable insights regarding risk and profitability, and establish a robust, reproducible development environment.

***

## 1. Project Setup and Environment

### 1.1 Git, GitHub, and CI/CD (Task 1 Complete)
* **Version Control:** Uses Git with a feature branching strategy (e.g., `task-1`, `task-2`, `task-3`, `task-4`) and Pull Request (PR) merging into `main`.
* **Code Quality:** Implemented a basic GitHub Action CI workflow (`ci.yml`) for code linting (Flake8).

### 1.2 Data Version Control (DVC) (Task 2 Complete)
To ensure **reproducibility** and **auditability**, all large data files are versioned using DVC, with Git only tracking small pointer files.

### 🛠️ Current Project Structure

The project now includes a modular code structure (`src/`) for reusable functions.

````

.
├── .dvc/                             \# DVC configuration directory
├── .github/
│   └── workflows/
│       └── ci.yml                    \# GitHub Actions for CI (Linting)
├── data/
│   ├── insurance\_data\_cleaned.csv    \# The actual data file (IGNORED by Git, tracked by DVC)
│   └── insurance\_data\_cleaned.csv.dvc \# DVC pointer file (TRACKED by Git)
├── src/                              \# Modular source code
│   ├── data\_processor.py             \# Functions for loading, cleaning, and metric calculation
│   └── plotting\_utils.py             \# Reusable functions for plotting
├── task\_1\_eda.ipynb                  \# Main analysis notebook
├── task\_3\_ab\_test.ipynb              \# Hypothesis testing notebook
├── task\_4\_modeling.ipynb             \# **Predictive Modeling and SHAP Analysis**
├── requirements.txt                  \# Python dependencies
└── README.md

````

***

## 🚀 Quickstart Guide

### 1. Environment Setup
1.  **Clone the repository (Use SSH if on a borrowed PC):**
    ```bash
    git clone git@github.com:rufta-g20/10academy-week3-insurance.git
    cd 10academy-week3-insurance
    ```
2.  **Activate the Environment:**
    ```bash
    conda activate venv
    ```
3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

### 2. Data Synchronization (DVC)
You must set up your local DVC remote and pull the data before running analysis.

1.  **Configure Local Remote:** Replace the placeholder with your storage path:
    ```bash
    dvc remote add -d localstorage C:\Users\YourUserName\dvc_remote_storage 
    ```
2.  **Pull Data:** This restores `data/insurance_data_cleaned.csv` from DVC storage.
    ```bash
    dvc pull
    ```

***

## 2. Analytical Tasks (All Tasks Complete)

### Task 1: EDA & Statistical Thinking (Complete)
* **Objective:** Understand risk, profitability, and data quality.
* **Result:** The notebook `task_1_eda.ipynb` is complete and uses a modular code structure defined in `src/`.

### Task 2: Data Version Control (DVC) (Complete)
* **Objective:** Establish a reproducible data pipeline.
* **Result:** Data is tracked via `dvc add` and stored in a local remote, ensuring auditability of input data.

### Task 3: A/B Hypothesis Testing (Complete)
* **Objective:** Use statistical tests (e.g., t-test) to validate assumptions about differences in key segments (e.g., Province A vs. Province B claim severity).
* **Result:** Key hypotheses regarding segments and risk factors were validated, confirming actionable insights for the models built in Task 4.

### Task 4: Risk-Based Predictive Modeling (Complete)

* **Objective:** Build robust models for a conceptual Risk-Based Premium framework: Premium $\propto$ (Predicted Probability of Claim $\times$ Predicted Claim Severity) + Expense + Profit.
* **Models Built:** **XGBoost Regressor** (Severity) and **XGBoost Classifier** (Frequency).
* **Interpretability:** Used **SHAP (SHapley Additive exPlanations)** to identify and quantify feature influence, providing direct inputs for refining the pricing formula.

### ❓ Guiding Questions Addressed (Key EDA Findings)

| Question | Status | Key Findings (Example Findings) |
| :--- | :--- | :--- |
| Overall Loss Ratio (TotalClaims / TotalPremium)? | **COMPLETE** | [Overall LR is 0.65, indicating high profitability before expenses.] |
| Variation by Province, VehicleType, Gender? | **COMPLETE** | [e.g., 'Truck' vehicles driven by 'Male' show the highest Loss Ratio.] |
| Distributions of key financial variables? | **COMPLETE** | [TotalClaims and TotalPremium are highly right-skewed, requiring log transformation for modeling.] |
| Temporal trends over 18 months? | **COMPLETE** | [Claim severity showed a notable increase in the last quarter.] |
| High/low claim vehicle makes/models? | **COMPLETE** | [e.g., 'Tesla' has the highest average claim amount due to high repair cost.] |
````