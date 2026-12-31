# Remote Work Productivity Drop Prediction Using Predictive Analytics

**Course:** MIS444 — Predictive Analytics in Business  
**Name:** Avian Chakma  
**ID:** 21204192  

## Project Overview
This project predicts whether a remote, hybrid, or on-site employee is likely to experience a productivity drop (`productivity_drop`: `1` = drop where `productivity_score < 75`, `0` = no drop) using machine learning classification techniques based on work-habit, wellness, and workplace factors. The objective is to develop a reliable model that helps HR and managers flag at-risk employees early and offer supportive interventions[cite: 4].

## Dataset
- **Source:** [Kaggle — Remote Work & Productivity Dataset 2025](https://www.kaggle.com/datasets/saitejabandaruin/remote-work-productivity-dataset-2025?resource=download)
- **Records:** 50,000 rows (0 duplicates, 0 missing values; spans 2018–2025)
- **Original columns:** 15 (`employee_id` verified unique and dropped; `productivity_score` dropped after creating target to prevent data leakage)
- **Clean shape before split:** 50,000 rows × 14 columns (13 predictors + 1 target)
- **Target variable:** `productivity_drop` (`0` = 49,272 / 98.54%, `1` = 728 / 1.46%)
- **Problem type:** Binary Classification
- **Train-test split:** 80:20 stratified (40,000 train / 10,000 test; 23 encoded features after Ordinal Encoding of `burnout_level` and One-Hot Encoding with `drop='first'` for nominal features)[cite: 4]

## Methodology
- Data cleaning, explicit ID removal, domain sanity checks, and IQR outlier inspection (all plausible rows retained)
- Leakage-free preprocessing (`OrdinalEncoder` for `burnout_level`, `OneHotEncoder` for `country`/`industry`/`work_mode`, `StandardScaler` inside linear pipelines only)
- Exploratory data analysis on training data only
- Feature selection using `RFECV` (`K = 4`) and a 6-method consensus matrix: Correlation, ANOVA F-test (`f_classif`), Chi-square (`chi2`), RFE (`LogisticRegression`), L1-Logistic, and Random Forest importance
- Model training and 5-fold stratified cross-validation comparison (`DummyClassifier`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`)
- Hyperparameter tuning using `GridSearchCV` (`class_weight='balanced'`)
- Hold-out test evaluation (ROC-AUC, PR-AUC, F1, Recall, Precision, Accuracy) and temporal validation check (`2018–2023` → `2024–2025`)
- Saved champion pipeline (`productivity_drop_model.joblib`)[cite: 4]

## Selected Features
The 6-method consensus feature-selection step kept **4 key predictors** (`≥ 4/6` votes):
- `tasks_completed` (6/6 votes)
- `sleep_hours_avg` (6/6 votes)
- `mental_health_score` (5/6 votes)
- `weekly_hours_worked` (4/6 votes)[cite: 4, 6]

## Model Performance

### 5-Fold Stratified Cross-Validation Comparison (Selected 4 Features)

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | CV Recall | Fit Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Balanced) | 0.9807 | 0.4695 | 0.2588 | 0.9571 | 0.43 |
| Gradient Boosting | 0.9802 | 0.5070 | 0.3690 | 0.2577 | 11.22 |
| Random Forest (Balanced) | 0.9765 | 0.4055 | 0.3567 | 0.8298 | 11.58 |
| Decision Tree (Balanced) | 0.9375 | 0.3794 | 0.2925 | 0.9072 | 0.42 |
| Dummy Baseline | 0.5000 | 0.0146 | 0.0000 | 0.0000 | 0.25 |[cite: 4, 12]

### Hyperparameter Tuning (`GridSearchCV` — CV ROC-AUC)
- **Tuned Random Forest** (`max_depth=8`, `min_samples_leaf=15`, `n_estimators=250`): **0.9810**
- **Tuned Logistic Regression** (`C=0.2`): **0.9807**[cite: 4]

### Best Model: Tuned Random Forest (Hold-Out Test Set, `n = 10,000`)

| Metric | Result |
| :--- | :---: |
| Test ROC-AUC | **0.9835** |
| Test PR-AUC | **0.4921** |
| Test Accuracy | **0.9413** |
| Test Recall (Class 1: Drop) | **0.9384** (137 of 146 drops caught) |
| Test Precision (Class 1: Drop) | **0.1916** |
| Test F1-score (Class 1: Drop) | **0.3182** |
| Temporal Validation ROC-AUC (`2018–2023` → `2024–2025`) | **0.9793** |[cite: 4, 5, 11]

Because productivity drops represent only **1.46%** of the dataset, raw accuracy (`98.54%` for a dummy baseline) is misleading. Using `class_weight='balanced'` allows the champion model to catch **137 out of 146** actual drops (**93.84% Recall**) with only **9 missed cases**, while flagging some false positives (`578`) for supportive check-ins rather than missing struggling employees[cite: 4, 5].

## Business Insights & Recommendations
- **Track Recall and PR-AUC, not Accuracy:** A dummy model predicting "No Drop" always scores 98.54% accuracy but catches 0 struggling employees. Use the saved pipeline (`productivity_drop_model.joblib`) as a monthly early-warning flag for supportive check-ins—never for automatic punishment.
- **Watch the 4 main warning signs:** Focus HR pulse checks on high `weekly_hours_worked` (near 55–60 hrs/week) combined with falling `tasks_completed`, low `sleep_hours_avg` (below ~6–7 hours), and dips in `mental_health_score`.
- **Tailor support by work mode:** Remote staff showed a slightly higher drop rate (~1.58%) than On-site (~1.40%) and Hybrid (~1.36%) staff. Provide targeted check-ins and clearer goals rather than one-size-fits-all return-to-office mandates.
- **Retrain before real-world use:** Because this Kaggle dataset is synthetic (e.g., `job_satisfaction` reaches `11.0` and `mental_health_score` clusters at `99–100`), organizations should retrain on verified internal HR data and keep a human manager in the loop[cite: 4, 10].

## How to Run
1. Download the `.ipynb` notebook and `archive.zip` (`.csv` dataset) from this repository.
2. Open the notebook in Google Colab.
3. Upload `archive.zip` when prompted.
4. Select **Runtime > Run all**.

## Limitations
The dataset is a synthetic cross-sectional benchmark rather than measured employee records from a single firm (for example, `job_satisfaction` ranges up to `11.0` and `mental_health_score` has a median of `99.0`). Extreme class imbalance (`1.46%` positive) also creates a trade-off between high Recall and lower Precision. Predictions capture statistical association rather than causation and should support management decisions rather than replace human judgment[cite: 4].

## AI Usage Disclosure
AI tools (Gemini) were used as a learning aid for refining the notebook structure, aligning markdown documentation with the actual CSV schema, implementing leakage-free Scikit-learn pipelines (ordinal vs. one-hot encoding), designing the 6-method feature-selection consensus comparison, and drafting evaluation code and business recommendations. All final code runs, interpretations, business recommendations, and conclusions were reviewed and verified against the executed notebook outputs[cite: 4].
