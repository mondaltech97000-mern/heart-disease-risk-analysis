# Heart Disease Prediction and Patient Risk Analysis

MCA project using machine learning to predict heart disease and group patients into Low, Medium and High risk levels, with explanations of each prediction.

Author: [your name]  |  Guide: [sir's name]  |  Year: [year]

## Problem
Heart disease is a leading cause of death worldwide, and many cases are found late. This project builds a decision-support model that predicts heart disease from routine clinical data, converts predictions into relative risk levels, and explains which factors drive each prediction.

## Dataset
Heart Failure Prediction Dataset (Kaggle, fedesoriano): 918 patients, 11 features and a target `HeartDisease`. It merges five public heart disease datasets (Cleveland, Hungarian, Switzerland, Long Beach VA, Stalog). 508 patients have heart disease (55.3%) and 410 do not.

Data issues found:
- 172 rows (18.7%) have Cholesterol = 0, treated as missing. Heart disease rate is 88.4% in these rows vs 47.7% in the rest (chi-square p < 0.001), which likely reflects how the source hospitals recorded data.
- 1 row has RestingBP = 0 (error), treated as missing.
- 79% of patients are male (725 male, 193 female).

## Method
1. Data understanding, EDA and statistical tests (chi-square, Mann-Whitney)
2. Stratified 80/20 train/test split (734 / 184), random_state = 42
3. Pipelines (median imputation, scaling, one-hot encoding) to avoid data leakage
4. Compared 6 models plus a dummy baseline with 5-fold stratified cross-validation
5. Tuned Logistic Regression, Random Forest and XGBoost (GridSearchCV, ROC-AUC)
6. Evaluated once on the untouched test set
7. Chose the decision threshold on training data only, then applied it once to the test set
8. Risk bands, SHAP explanations and a male vs female fairness check

## Results
Cross-validated ROC-AUC of the tuned models (training data): Logistic Regression 0.922, Random Forest 0.932, XGBoost 0.931. Differences are within noise.

Test set (184 patients, final model Logistic Regression):

| Threshold | Recall | Precision | Missed sick | False alarms |
|---|---|---|---|---|
| 0.50 | 0.912 | 0.886 | 9 | 12 |
| 0.35 | 0.941 | 0.850 | 6 | 17 |

Test ROC-AUC was 0.933 (consistent with cross-validation).

Risk bands (Low < 0.35, Medium 0.35 to 0.70, High >= 0.70): disease rate on the test set was 8.5%, 62.5% and 93.8%. These are relative risk levels within this dataset, not real-world absolute risk.

Top factors (SHAP): ST slope, chest pain type (ASY), exercise angina, Oldpeak, MaxHR, fasting blood sugar.

![SHAP summary](reports/figures/08_shap_summary.png)

## Fairness
Cross-validated recall was 0.942 for men and 0.795 for women (44 sick women in training). The model misses more sick women than sick men. The test set has only 6 sick women, so test figures for women are unreliable.

## Limitations
- Small dataset (918 patients) merged from several hospitals, old data, and mostly male
- Only one dataset: no external validation, so results may not hold on other hospitals
- Test set of 184 patients gives uncertain estimates (a few percentage points)
- Lower recall for women
- Cholesterol zeros are likely a data collection artifact
- This is a decision-support tool, not a medical diagnosis, and not for clinical use

## Project structure
```
data/raw/        original dataset (not edited)
data/processed/  train and test splits
notebooks/       01 data understanding, 02 EDA, 03 preprocessing, 04 modeling,
                 05 tuning and evaluation, 06 SHAP and fairness
models/          saved final model
reports/figures/ charts
```

## How to run
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Then run the notebooks in order. Notebooks 04 to 06 contain a `ROOT` path near the top; change it to your project folder.

## Reference
Detrano et al. (1989), International application of a new probability algorithm for the diagnosis of coronary artery disease, American Journal of Cardiology 64, 304-310. Dataset: fedesoriano, Heart Failure Prediction Dataset, Kaggle.