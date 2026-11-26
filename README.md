# ❤️ Heart Disease Prediction and Patient Risk Analysis

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?logo=scikitlearn&logoColor=white" alt="Machine Learning"/>
  <img src="https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white" alt="Jupyter"/>
  <img src="https://img.shields.io/badge/Explainable%20AI-SHAP-purple" alt="SHAP"/>
  <img src="https://img.shields.io/badge/Project-2026-success" alt="Project 2026"/>
</p>

<p align="center">
  A Machine Learning project that predicts heart disease, estimates patient risk levels, and explains model predictions using Explainable AI (SHAP).
</p>

<p align="center">
  <b>Developed by Akash Mondal | MCA Project | 2026</b>
</p>

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Project Objectives](#-project-objectives)
- [Dataset Description](#-dataset-description)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Data Preprocessing](#-data-preprocessing)
- [Machine Learning Models](#-machine-learning-models)
- [Model Performance](#-model-performance)
- [Patient Risk Classification](#-patient-risk-classification)
- [Explainable AI (SHAP)](#-explainable-ai-shap)
- [Fairness Analysis](#-fairness-analysis)
- [Project Architecture](#-project-architecture)
- [Technologies Used](#-technologies-used)
- [Installation and Setup](#-installation-and-setup)
- [How to Run the Project](#-how-to-run-the-project)
- [Key Findings](#-key-findings)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)
- [References](#-references)
- [Author](#-author)

---

## 🩺 Project Overview

Heart disease is one of the major health challenges worldwide. Early identification of potential risk factors can help support better healthcare decisions.

This project develops a Machine Learning-based heart disease prediction and patient risk analysis system using the **Heart Failure Prediction Dataset**.

The project uses clinical information to predict the likelihood of heart disease and categorizes patients into three relative risk levels:

- 🟢 Low Risk
- 🟡 Medium Risk
- 🔴 High Risk

In addition to prediction, the project explores model explainability using SHAP and evaluates model fairness across male and female patient groups.

The final selected model is **Logistic Regression**, based on its competitive performance and suitability for probability-based risk analysis.

> **Important:** This is an academic research and decision-support project. It is not a medical diagnostic system and must not be used to make clinical decisions.

---

## 🎯 Project Objectives

1. Analyze patient clinical data to understand heart disease patterns.
2. Perform Exploratory Data Analysis (EDA) using statistical methods and visualizations.
3. Identify missing, invalid, and unusual data values.
4. Apply appropriate data preprocessing techniques.
5. Train and compare multiple Machine Learning algorithms.
6. Optimize model hyperparameters using GridSearchCV.
7. Evaluate models using appropriate classification metrics.
8. Classify patients into Low, Medium, and High relative risk groups.
9. Explain model predictions using SHAP.
10. Examine model fairness across different gender groups.

---

## 📊 Dataset Description

**Dataset Name:** Heart Failure Prediction Dataset

**Source:** Kaggle – fedesoriano

**Dataset Link:**  
https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

### Dataset Information

| Attribute | Description |
|---|---|
| Total Records | 918 patients |
| Input Features | 11 |
| Target Variable | HeartDisease |
| Positive Cases | 508 |
| Negative Cases | 410 |
| Data Type | Clinical / Tabular |
| Problem Type | Binary Classification |

### Input Features

| Feature | Description |
|---|---|
| Age | Patient's age |
| Sex | Patient's sex |
| ChestPainType | Type of chest pain |
| RestingBP | Resting blood pressure |
| Cholesterol | Serum cholesterol level |
| FastingBS | Fasting blood sugar |
| RestingECG | Resting electrocardiogram results |
| MaxHR | Maximum heart rate |
| ExerciseAngina | Exercise-induced angina |
| Oldpeak | ST depression |
| ST_Slope | Slope of the peak exercise ST segment |

### Target Variable

`HeartDisease`

- `0` – No heart disease
- `1` – Heart disease

### Data Quality Observations

During dataset analysis, the following issues were identified:

- 172 records contained zero cholesterol values, which were treated as missing values.
- One record contained an invalid resting blood pressure value of zero.
- The dataset had an imbalance in gender representation, with 725 male and 193 female patients.
- The dataset combines records from multiple historical heart disease datasets.

---

## 📈 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the distribution of clinical features and their relationships with heart disease.

### 1. Target Distribution

Shows the distribution of patients with and without heart disease.

![Target Distribution](reports/figures/01_target_distribution.png)

### 2. Age Distribution

Analyzes the age distribution of patients in the dataset.

![Age Distribution](reports/figures/02_age_distribution.png)

### 3. Chest Pain Analysis

Examines different chest pain categories and their relationship with heart disease.

![Chest Pain Type](reports/figures/03_chest_pain_type.png)

### 4. Gender and Disease Rate

Compares heart disease rates across male and female patient groups.

![Sex Disease Rate](reports/figures/04_sex_disease_rate.png)

### 5. Numerical Feature Analysis

Uses boxplots to explore the distributions and outliers of numerical clinical features.

![Numeric Boxplots](reports/figures/05_numeric_boxplots.png)

### 6. ST Slope Analysis

Examines the relationship between ST slope categories and heart disease.

![ST Slope](reports/figures/06_angina_slope.png)

### 7. Correlation Analysis

Visualizes relationships between numerical variables using a correlation heatmap.

![Correlation Heatmap](reports/figures/07_correlation_heatmap.png)

---

## ⚙️ Data Preprocessing

The following preprocessing techniques were applied:

1. Identified invalid and missing values.
2. Converted zero cholesterol values into missing values.
3. Treated invalid resting blood pressure values as missing.
4. Applied median imputation for numerical features.
5. Applied feature scaling to numerical variables.
6. Applied One-Hot Encoding to categorical variables.
7. Used stratified train-test splitting.
8. Implemented preprocessing pipelines to prevent data leakage.

### Train-Test Split

| Dataset | Records |
|---|---:|
| Training Set | 734 |
| Testing Set | 184 |
| Total | 918 |

- Test Size: 20%
- Random State: 42
- Stratification: Enabled

---

## 🤖 Machine Learning Models

Multiple Machine Learning algorithms were compared to identify a suitable prediction model.

The project includes:

1. Logistic Regression
2. Random Forest
3. XGBoost
4. Other classification models evaluated in the modeling notebook
5. Dummy Classifier as a baseline

### Hyperparameter Optimization

GridSearchCV was used to optimize selected models.

The optimization process focused on ROC-AUC using 5-fold stratified cross-validation.

The final model was selected after comparing predictive performance and evaluating its behavior on the held-out test dataset.

**Selected Final Model: Logistic Regression**

---

## 🏆 Model Performance

### Cross-Validation Results

The following results were obtained from tuned models using training data.

| Model | Cross-Validation ROC-AUC |
|---|---:|
| Logistic Regression | 0.922 |
| Random Forest | 0.932 |
| XGBoost | 0.931 |

The results indicate competitive performance across the three models.

### Final Test Results

**Final Model: Logistic Regression**

| Metric | Result |
|---|---:|
| Test ROC-AUC | 0.933 |
| Test Records | 184 |
| Recall at 0.35 Threshold | 94.1% |
| Precision at 0.35 Threshold | 85.0% |

### Decision Threshold Comparison

| Threshold | Recall | Precision | Missed Positive Cases | False Alarms |
|---|---:|---:|---:|---:|
| 0.50 | 91.2% | 88.6% | 9 | 12 |
| 0.35 | 94.1% | 85.0% | 6 | 17 |

A lower classification threshold increases recall while also increasing false positives.

The threshold of 0.35 was selected using training data and subsequently evaluated on the untouched test set.

---

## 🚦 Patient Risk Classification

The model's predicted probabilities are converted into three relative risk categories.

| Risk Level | Probability Range |
|---|---|
| 🟢 Low Risk | Below 0.35 |
| 🟡 Medium Risk | 0.35 to below 0.70 |
| 🔴 High Risk | 0.70 or above |

### Test Dataset Risk Analysis

| Risk Category | Observed Disease Rate |
|---|---:|
| Low Risk | 8.5% |
| Medium Risk | 62.5% |
| High Risk | 93.8% |

These risk categories represent relative risk groups within this dataset. They are not calibrated real-world medical risk estimates.

---

## 🔍 Explainable AI (SHAP)

Explainable AI techniques were used to understand which features influence the model's predictions.

SHAP (SHapley Additive exPlanations) helps explain the contribution of individual features to model output.

### SHAP Summary Plot

![SHAP Summary](reports/figures/08_shap_summary.png)

### Important Features Identified

The analysis highlighted the following important features:

1. ST Slope
2. Chest Pain Type (ASY)
3. Exercise Angina
4. Oldpeak
5. Maximum Heart Rate (MaxHR)
6. Fasting Blood Sugar

SHAP improves model interpretability by helping explain how different clinical features contribute to individual predictions and overall model behavior.

---

## ⚖️ Fairness Analysis

The project also evaluates whether model performance differs between male and female patient groups.

### Cross-Validated Recall

| Gender Group | Recall |
|---|---:|
| Male | 94.2% |
| Female | 79.5% |

### Observations

- The model achieved higher recall for male patients.
- Female patients had lower recall in cross-validation.
- Only 44 positive female cases were available in the training data.
- The test set contained only 6 positive female cases, making subgroup test estimates unreliable.

This analysis highlights the importance of evaluating fairness and representation when developing healthcare-related Machine Learning models.

---

## 📁 Project Architecture

```text
heart-disease-risk-analysis/
│
├── data/
│   ├── raw/
│   │   └── Original dataset
│   │
│   └── processed/
│       └── Processed data and train-test splits
│
├── models/
│   └── Saved trained model
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_modeling.ipynb
│   ├── 05_tuning_evaluation.ipynb
│   └── 06_explainability_fairness.ipynb
│
├── reports/
│   └── figures/
│       ├── 01_target_distribution.png
│       ├── 02_age_distribution.png
│       ├── 03_chest_pain_type.png
│       ├── 04_sex_disease_rate.png
│       ├── 05_numeric_boxplots.png
│       ├── 06_angina_slope.png
│       ├── 07_correlation_heatmap.png
│       └── 08_shap_summary.png
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning and preprocessing |
| XGBoost | Gradient boosting |
| SHAP | Model explainability |
| SciPy | Statistical analysis |
| Jupyter Notebook | Interactive development |
| Git & GitHub | Version control |

---

## 💻 Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/mondaltech97000-mern/heart-disease-risk-analysis.git
```

### Step 2: Navigate to the Project Directory

```bash
cd heart-disease-risk-analysis
```

### Step 3: Create a Virtual Environment

**Windows:**

```powershell
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then activate the environment again.

### Step 5: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 6: Launch Jupyter Notebook

```bash
jupyter notebook
```

---

## ▶️ How to Run the Project

Open the `notebooks` directory and execute the notebooks in the following order:

| Notebook | Description |
|---|---|
| 01_data_understanding.ipynb | Dataset loading and initial understanding |
| 02_eda.ipynb | Exploratory Data Analysis |
| 03_preprocessing.ipynb | Data cleaning and preprocessing |
| 04_modeling.ipynb | Model training and comparison |
| 05_tuning_evaluation.ipynb | Hyperparameter tuning and evaluation |
| 06_explainability_fairness.ipynb | SHAP explainability and fairness analysis |

**Important:** Notebooks 04–06 contain a `ROOT` path configuration near the beginning. Check that it points to your local project directory before execution.

Run the notebooks sequentially because later notebooks may depend on data and model artifacts generated by earlier notebooks.

---

## 💡 Key Findings

- The dataset contains 918 patient records and 11 clinical input features.
- Cholesterol and resting blood pressure contain invalid zero values that require preprocessing.
- Logistic Regression achieved a test ROC-AUC of 0.933.
- A 0.35 decision threshold achieved 94.1% recall on the test dataset.
- ST Slope and Chest Pain Type were among the important SHAP features.
- The fairness analysis identified lower cross-validated recall for female patients.
- Risk categorization provides an additional way to interpret predicted probabilities.

---

## ⚠️ Limitations

1. The dataset contains only 918 records.
2. The dataset combines historical records from different sources.
3. The patient distribution is heavily male-dominated.
4. External validation on independent hospital datasets has not been performed.
5. Test-set performance estimates have uncertainty because of the limited sample size.
6. The model demonstrates lower cross-validated recall for female patients.
7. Cholesterol zero values may reflect historical data collection practices.
8. The model is intended for academic research and is not approved for clinical diagnosis.

---

## 🚀 Future Improvements

- Validate the model using larger and more diverse datasets.
- Improve fairness across patient subgroups.
- Explore additional Machine Learning and ensemble algorithms.
- Perform probability calibration and more comprehensive subgroup evaluation.
- Develop an interactive web application for educational demonstration.
- Add a user-friendly interface for exploring model predictions and SHAP explanations.

---

## 📚 References

1. fedesoriano, **Heart Failure Prediction Dataset**, Kaggle.  
   https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

2. Detrano, R., et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 64, 304–310.

3. Lundberg, S. M., & Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems*.

4. Scikit-learn Documentation:  
   https://scikit-learn.org/

5. SHAP Documentation:  
   https://shap.readthedocs.io/

---

## 👨‍💻 Author

**Akash Mondal**

MCA Student | Data Science & Machine Learning Enthusiast

- GitHub: https://github.com/mondaltech97000-mern
- Project Repository: https://github.com/mondaltech97000-mern/heart-disease-risk-analysis

---

<p align="center">
  ⭐ If you find this project interesting, consider giving the repository a star!
</p>

<p align="center">
  <b>Built with Python, Machine Learning, and Explainable AI.</b>
</p>
