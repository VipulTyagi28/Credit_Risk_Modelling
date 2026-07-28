# =============================================================================
# Credit Risk Modeling — Data Preprocessing & Feature Engineering Pipeline
# =============================================================================
# Author  : Vipul Tyagi
# Role    : Data Analyst — VM Mining Technologies Pvt. Ltd.
# Purpose : End-to-end preprocessing pipeline for credit risk classification
#           Classifies loan applicants into risk segments: P1 (Low) → P4 (High)
# Tools   : Python, Pandas, NumPy, SciPy, Statsmodels, Scikit-learn, XGBoost
# =============================================================================


# ── 1. IMPORTS ────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from scipy.stats import chi2_contingency, f_oneway
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import xgboost as xgb


# ── 2. LOAD DATA ──────────────────────────────────────────────────────────────
# Two structured datasets provided by the client:
#   case_study1 : Customer demographic & loan application data
#   case_study2 : Customer financial behaviour & credit history data

print("=" * 60)
print("STEP 1: Loading Data")
print("=" * 60)

a1 = pd.read_excel("Credit_risk_excel_files/case_study1.xlsx")
a2 = pd.read_excel("Credit_risk_excel_files/case_study2.xlsx")

df1 = a1.copy()
df2 = a2.copy()

print(f"Dataset 1 shape : {df1.shape}")
print(f"Dataset 2 shape : {df2.shape}")


# ── 3. MISSING VALUE TREATMENT ────────────────────────────────────────────────
# Note: Missing values in this dataset are encoded as -99999 (not NaN)
# Strategy:
#   - df1: Remove rows where Age_Oldest_TL == -99999 (key anchor column)
#   - df2: Drop columns where more than 10,000 rows have -99999 (too much missingness)
#          Then drop remaining rows with any -99999 value

print("\n" + "=" * 60)
print("STEP 2: Missing Value Treatment")
print("=" * 60)

# Dataset 1 — remove rows with missing anchor column
before = df1.shape[0]
df1 = df1.loc[df1['Age_Oldest_TL'] != -99999]
print(f"df1: Removed {before - df1.shape[0]} rows with missing Age_Oldest_TL")

# Dataset 2 — drop columns with excessive missingness (>10,000 rows)
columns_to_be_removed = []
for col in df2.columns:
    if df2.loc[df2[col] == -99999].shape[0] > 10000:
        columns_to_be_removed.append(col)

df2 = df2.drop(columns_to_be_removed, axis=1)
print(f"df2: Dropped {len(columns_to_be_removed)} columns with >10,000 missing values")
print(f"     Columns dropped: {columns_to_be_removed}")

# Drop remaining rows with -99999 values
before = df2.shape[0]
for col in df2.columns:
    df2 = df2.loc[df2[col] != -99999]
print(f"df2: Removed {before - df2.shape[0]} rows with remaining missing values")


# ── 4. MERGE DATASETS ─────────────────────────────────────────────────────────
# Merge on PROSPECTID (unique customer identifier)
# Inner join ensures no nulls from unmatched records

print("\n" + "=" * 60)
print("STEP 3: Merging Datasets on PROSPECTID")
print("=" * 60)

# Check for common columns before merge
common_cols = [col for col in df1.columns if col in df2.columns]
print(f"Common columns: {common_cols}")

df = pd.merge(df1, df2, how='inner', on='PROSPECTID')
print(f"Merged dataset shape: {df.shape}")
print(f"Target variable distribution:\n{df['Approved_Flag'].value_counts()}")


# ── 5. FEATURE SELECTION — CATEGORICAL (CHI-SQUARE TEST) ─────────────────────
# Chi-Square tests whether a categorical feature is independent of the target
# If p-value <= 0.05 → significant relationship → keep the feature

print("\n" + "=" * 60)
print("STEP 4: Feature Selection — Categorical Features (Chi-Square Test)")
print("=" * 60)

categorical_features = ['MARITALSTATUS', 'EDUCATION', 'GENDER',
                         'last_prod_enq2', 'first_prod_enq2']

selected_categorical = []
for feature in categorical_features:
    chi2, pval, _, _ = chi2_contingency(
        pd.crosstab(df[feature], df['Approved_Flag'])
    )
    status = "SELECTED" if pval <= 0.05 else "REJECTED"
    print(f"  {feature:<25} p-value: {pval:.6f}  →  {status}")
    if pval <= 0.05:
        selected_categorical.append(feature)

print(f"\nSelected categorical features: {selected_categorical}")


# ── 6. FEATURE SELECTION — NUMERICAL (VIF + ANOVA) ───────────────────────────
# Step A: VIF (Variance Inflation Factor) — removes multicollinear features
#         VIF > 6 means the feature is highly correlated with others → remove
# Step B: ANOVA — checks if feature means differ significantly across risk segments
#         p-value <= 0.05 → feature is informative for the target → keep

print("\n" + "=" * 60)
print("STEP 5: Feature Selection — Numerical Features (VIF + ANOVA)")
print("=" * 60)

numeric_columns = [
    col for col in df.columns
    if df[col].dtype != 'object' and col not in ['PROSPECTID', 'Approved_Flag']
]
print(f"Total numerical features before VIF: {len(numeric_columns)}")

# -- VIF: Sequential removal of multicollinear features --
print("\n  Running VIF analysis (threshold: VIF <= 6)...")
vif_data = df[numeric_columns].copy()
columns_to_be_kept = []
column_index = 0

for i in range(len(numeric_columns)):
    vif_value = variance_inflation_factor(vif_data.values, column_index)
    if vif_value <= 6:
        columns_to_be_kept.append(numeric_columns[i])
        column_index += 1
    else:
        vif_data = vif_data.drop(numeric_columns[i], axis=1)
        print(f"  Removed '{numeric_columns[i]}' — VIF: {vif_value:.2f}")

print(f"\n  Features retained after VIF: {len(columns_to_be_kept)}")

# -- ANOVA: Keep features with significant difference across P1-P4 groups --
print("\n  Running ANOVA (threshold: p-value <= 0.05)...")
columns_to_be_kept_numerical = []

for feature in columns_to_be_kept:
    values = list(df[feature])
    groups = list(df['Approved_Flag'])

    group_P1 = [v for v, g in zip(values, groups) if g == 'P1']
    group_P2 = [v for v, g in zip(values, groups) if g == 'P2']
    group_P3 = [v for v, g in zip(values, groups) if g == 'P3']
    group_P4 = [v for v, g in zip(values, groups) if g == 'P4']

    f_stat, p_value = f_oneway(group_P1, group_P2, group_P3, group_P4)

    if p_value <= 0.05:
        columns_to_be_kept_numerical.append(feature)
    else:
        print(f"  Removed '{feature}' — ANOVA p-value: {p_value:.4f}")

print(f"\n  Features retained after ANOVA: {len(columns_to_be_kept_numerical)}")


# ── 7. FINAL FEATURE SET ──────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 6: Finalising Feature Set")
print("=" * 60)

all_features = columns_to_be_kept_numerical + selected_categorical
df = df[all_features + ['Approved_Flag']]

print(f"Final features selected : {len(all_features)}")
print(f"Numerical features      : {len(columns_to_be_kept_numerical)}")
print(f"Categorical features    : {len(selected_categorical)}")
print(f"Final dataset shape     : {df.shape}")


# ── 8. FEATURE ENGINEERING — ENCODING ────────────────────────────────────────
# EDUCATION is ordinal (has natural order) → Label Encoding
# MARITALSTATUS, GENDER, last_prod_enq2, first_prod_enq2 are nominal → One-Hot Encoding

print("\n" + "=" * 60)
print("STEP 7: Feature Engineering — Encoding")
print("=" * 60)

# Ordinal encoding for EDUCATION
# Mapping: SSC=1, 12TH=2, GRADUATE=3, UNDERGRADUATE=3, POST-GRADUATE=4,
#          PROFESSIONAL=3, OTHERS=1
education_map = {
    'SSC'           : 1,
    '12TH'          : 2,
    'GRADUATE'      : 3,
    'UNDER GRADUATE': 3,
    'POST-GRADUATE' : 4,
    'PROFESSIONAL'  : 3,
    'OTHERS'        : 1
}

for category, value in education_map.items():
    df.loc[df['EDUCATION'] == category, 'EDUCATION'] = value

df['EDUCATION'] = df['EDUCATION'].astype(int)
print("  EDUCATION label encoded (ordinal mapping applied)")
print(f"  EDUCATION value counts:\n{df['EDUCATION'].value_counts().sort_index()}")

# One-hot encoding for nominal categorical features
nominal_features = ['MARITALSTATUS', 'GENDER', 'last_prod_enq2', 'first_prod_enq2']
df_encoded = pd.get_dummies(df, columns=nominal_features)
print(f"\n  One-hot encoding applied to: {nominal_features}")
print(f"  Dataset shape after encoding: {df_encoded.shape}")


# ── 9. MODEL TRAINING & EVALUATION ───────────────────────────────────────────
# Three models evaluated: Random Forest, XGBoost, Decision Tree
# XGBoost selected as final model based on best accuracy

print("\n" + "=" * 60)
print("STEP 8: Model Training & Evaluation")
print("=" * 60)

y = df_encoded['Approved_Flag']
X = df_encoded.drop(['Approved_Flag'], axis=1)

def evaluate_model(model_name, y_test, y_pred):
    """Print accuracy, precision, recall and F1 for each risk class."""
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred)
    print(f"\n  [{model_name}] Accuracy: {accuracy:.4f}")
    for i, segment in enumerate(['P1', 'P2', 'P3', 'P4']):
        print(f"    {segment} — Precision: {precision[i]:.2f}  "
              f"Recall: {recall[i]:.2f}  F1: {f1[i]:.2f}")
    return accuracy


# ── Model 1: Random Forest ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
rf_acc = evaluate_model("Random Forest", y_test, y_pred_rf)


# ── Model 2: Decision Tree ────────────────────────────────────────────────────
dt_model = DecisionTreeClassifier(max_depth=20, min_samples_split=10)
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)
dt_acc = evaluate_model("Decision Tree", y_test, y_pred_dt)


# ── Model 3: XGBoost (selected as final model) ────────────────────────────────
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train_xgb, X_test_xgb, y_train_xgb, y_test_xgb = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

xgb_model = xgb.XGBClassifier(objective='multi:softmax', num_class=4)
xgb_model.fit(X_train_xgb, y_train_xgb)
y_pred_xgb = xgb_model.predict(X_test_xgb)
xgb_acc = evaluate_model("XGBoost", y_test_xgb, y_pred_xgb)


# ── 10. HYPERPARAMETER TUNING (XGBoost) ───────────────────────────────────────
# Grid search over key XGBoost parameters to optimise accuracy

print("\n" + "=" * 60)
print("STEP 9: Hyperparameter Tuning — XGBoost (GridSearchCV)")
print("=" * 60)

param_grid = {
    'n_estimators' : [50, 100, 200],
    'max_depth'    : [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2],
}

xgb_tuned = xgb.XGBClassifier(objective='multi:softmax', num_class=4)
grid_search = GridSearchCV(
    estimator=xgb_tuned,
    param_grid=param_grid,
    cv=3,
    scoring='accuracy',
    n_jobs=-1
)
grid_search.fit(X_train_xgb, y_train_xgb)

print(f"  Best Parameters : {grid_search.best_params_}")
best_accuracy = grid_search.best_estimator_.score(X_test_xgb, y_test_xgb)
print(f"  Best Test Accuracy: {best_accuracy:.4f}")


# ── 11. SUMMARY ───────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("PIPELINE SUMMARY")
print("=" * 60)
print(f"  Features selected (numerical)  : {len(columns_to_be_kept_numerical)}")
print(f"  Features selected (categorical): {len(selected_categorical)}")
print(f"  Final encoded feature count    : {X.shape[1]}")
print(f"  Random Forest Accuracy         : {rf_acc:.4f}")
print(f"  Decision Tree Accuracy         : {dt_acc:.4f}")
print(f"  XGBoost Accuracy (tuned)       : {best_accuracy:.4f}")
print(f"  Selected Model                 : XGBoost")
print(f"  Best Params                    : {grid_search.best_params_}")
print("\n  Pipeline complete. Model-ready dataset delivered to modeling team.")
print("=" * 60)
