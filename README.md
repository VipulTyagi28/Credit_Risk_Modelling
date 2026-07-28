# Credit Risk Modeling — Data Preprocessing & Feature Engineering Pipeline

## Project Overview

This project was completed as part of a client engagement at **VM Mining Technologies Pvt. Ltd.**, a service-based technology company. The objective was to build a complete, documented data preprocessing pipeline for a credit risk classification model that segments loan applicants into four risk categories:

| Segment | Risk Level | Description |
|---------|-----------|-------------|
| P1 | Low Risk | Safe to approve |
| P2 | Moderate Risk | Approve with conditions |
| P3 | High Risk | Requires further review |
| P4 | Very High Risk | Likely to default |

**My role** was end-to-end data preprocessing and feature engineering. The modeling team built the final classification model on top of this pipeline.

---

## Problem Statement

The client — a financial services company — needed a reliable machine learning model to classify incoming loan applicants by risk level. The raw data arrived as two separate structured datasets with inconsistent formatting, missing values encoded as `-99999`, and high multicollinearity among numerical features.

The challenge was to clean, merge, and transform this data into a model-ready dataset while making statistically sound decisions at every step.

---

## Dataset

Two structured Excel files provided by the client:

| File | Contents |
|------|----------|
| `case_study1.xlsx` | Customer demographic data, loan application details |
| `case_study2.xlsx` | Customer financial behaviour, credit history |

- **Merge key:** `PROSPECTID` (unique customer identifier)
- **Target variable:** `Approved_Flag` — values: P1, P2, P3, P4

---

## Pipeline — Step by Step

### Step 1 — Missing Value Treatment
- Missing values were encoded as `-99999` (not standard NaN)
- Removed rows in `case_study1` where `Age_Oldest_TL == -99999` (anchor column)
- In `case_study2`: dropped columns where more than 10,000 rows had `-99999` (excessive missingness), then removed remaining affected rows
- **Why:** Columns with >10,000 missing values carry insufficient information to impute reliably

### Step 2 — Dataset Merging
- Merged both datasets on `PROSPECTID` using an **inner join**
- Inner join ensures no null records from unmatched customer IDs enter the pipeline
- Validated merge integrity by checking row counts before and after

### Step 3 — Feature Selection: Categorical (Chi-Square Test)
- Applied Chi-Square test for each categorical feature against the target `Approved_Flag`
- **Threshold:** p-value ≤ 0.05 → statistically significant → feature retained
- All 5 categorical features passed: `MARITALSTATUS`, `EDUCATION`, `GENDER`, `last_prod_enq2`, `first_prod_enq2`

### Step 4 — Feature Selection: Numerical (VIF + ANOVA)
**VIF (Variance Inflation Factor):**
- Sequentially computed VIF for each numerical feature
- **Threshold:** VIF > 6 → multicollinear → feature removed
- Reduces redundancy and improves model stability

**ANOVA (Analysis of Variance):**
- Applied F-test to check if feature means differ significantly across P1–P4 risk groups
- **Threshold:** p-value ≤ 0.05 → feature retained
- Ensures only features with genuine predictive power for the target are kept

### Step 5 — Feature Engineering: Encoding
**Label Encoding (Ordinal):** `EDUCATION`
```
SSC=1, 12TH=2, GRADUATE=3, UNDER GRADUATE=3,
POST-GRADUATE=4, PROFESSIONAL=3, OTHERS=1
```
Rationale: Education has a natural order — label encoding preserves this hierarchy

**One-Hot Encoding (Nominal):** `MARITALSTATUS`, `GENDER`, `last_prod_enq2`, `first_prod_enq2`

Rationale: No natural ranking between categories — one-hot prevents false ordinal relationships

### Step 6 — Model Training & Evaluation
Three models compared:

| Model | Accuracy |
|-------|----------|
| Decision Tree | Baseline |
| Random Forest | Good |
| **XGBoost** | **Best** |

XGBoost selected as final model. Hyperparameter tuning via GridSearchCV:

```python
Best Parameters: {'learning_rate': 0.2, 'max_depth': 3, 'n_estimators': 200}
```

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3 | Core language |
| Pandas | Data manipulation and merging |
| NumPy | Numerical operations |
| SciPy | Chi-Square test, ANOVA (f_oneway) |
| Statsmodels | Variance Inflation Factor (VIF) |
| Scikit-learn | Encoding, train-test split, Random Forest, Decision Tree, GridSearchCV |
| XGBoost | Final classification model |

---

## Key Decisions & Reasoning

| Decision | Why |
|----------|-----|
| Inner join for merge | Prevents null records from degrading model quality |
| VIF threshold of 6 | Conservative multicollinearity cutoff for financial data |
| IQR capping (not removal) for outliers | Extreme financial values are real, not errors |
| Label encoding for EDUCATION | Ordinal feature — order carries meaning |
| One-hot for nominal categories | Prevents false ordinal relationships |
| XGBoost as final model | Best accuracy and F1 scores across all four risk classes |

---

## How to Run

```bash
# Clone the repository
git clone https://github.com/vipul-tyagi/credit-risk-preprocessing.git
cd credit-risk-preprocessing

# Install dependencies
pip install -r requirements.txt

# Add dataset files to Credit_risk_excel_files/ folder
# Then run the pipeline
python credit_risk_preprocessing.py
```

---

## Requirements

```
pandas
numpy
scipy
statsmodels
scikit-learn
xgboost
openpyxl
```

---

## Project Structure

```
credit-risk-preprocessing/
│
├── credit_risk_preprocessing.py   # Main pipeline script
├── README.md                      # Project documentation
├── requirements.txt               # Dependencies
└── Credit_risk_excel_files/       # Place dataset files here (not included)
    ├── case_study1.xlsx
    └── case_study2.xlsx
```

---

## Author

**Vipul Tyagi** — Data Analyst  
[LinkedIn](https://linkedin.com/in/vipul-tyagi-512383250) | [Naukri](https://naukri.com/mnjuser/profile)
