# 10 Academy - Week 3: Insurance Analytics & Model Interpretability

## 🎯 Project Overview
This project focuses on building foundational analytical skills using an insurance claims and policy dataset. The primary goal is to perform deep Exploratory Data Analysis (EDA), apply statistical thinking to uncover actionable insights regarding risk and profitability, and set up a professional development and CI/CD environment.

## 1. Task 1.1: Git, GitHub, and CI/CD
This task established the project's development workflow.

### Key Deliverables:
* **Repository Structure:** Hosted on GitHub.
* **Version Control:** Utilized Git with branching (`task-1`) and descriptive commits.
* **CI/CD Setup:** Implemented a basic GitHub Action workflow (CI check) for code quality.
* **Development Environment:** Setup using **Conda** for isolated dependency management.

## 2. Task 1.2: Project Planning - EDA & Statistical Thinking

### 📋 Objectives
To develop a foundational understanding of the insurance data, assess its quality, and uncover initial patterns in risk and profitability.

### ❓ Guiding Questions Addressed (EDA Insights)
| Question | Status | Key Findings (To be filled during EDA) |
| :--- | :--- | :--- |
| Overall Loss Ratio (TotalClaims / TotalPremium)? | **IN PROGRESS** | [e.g., Overall LR is 0.65, indicating high profitability before expenses.] |
| Variation by Province, VehicleType, Gender? | **IN PROGRESS** | [e.g., 'Truck' vehicles driven by 'Male' show the highest Loss Ratio.] |
| Distributions of key financial variables? | **COMPLETE** | [e.g., TotalClaims and TotalPremium are highly right-skewed, suggesting outlier treatment is necessary.] |
| Temporal trends over 18 months? | **IN PROGRESS** | [e.g., Claim severity showed a notable increase in the last quarter.] |
| High/low claim vehicle makes/models? | **IN PROGRESS** | [e.g., 'Tesla' has the highest average claim amount due to high repair cost.] |

### 🛠️ Current Project Structure

````

.
├── .github/
│   └── workflows/
│       └── ci.yml             \# GitHub Actions for CI (Linting/Testing)
├── data/
│   └── insurance\_data.csv       \# (Extracted Data File)
├── task\_1\_eda.ipynb           \# Main analysis notebook for Task 1
├── requirements.txt           \# Python dependencies
└── README.md                  \# This file

````

## 🚀 Getting Started

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/rufta-g20/10academy-week3-insurance
    cd 10academy-week3-insurance
    ```
2.  **Activate the Environment (Conda):**
    ```bash
    conda activate venv
    ```
    *(If the environment doesn't exist, create it first: `conda create -n venv python=3.11 -y`)*
3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
4.  **Start Analysis:** Open `task_1_eda.ipynb` in VS Code and continue the EDA.