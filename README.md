# **Remote Work Productivity Drop Prediction Using Predictive Analytics**

**Course:** MIS444 — Predictive Analytics in Business  
**Name:** Avian Chakma  
**ID:** 21204192  

## **Project Overview**
This project predicts whether a remote or hybrid employee is likely to experience a productivity drop (`productivity_drop`: `1` = drop, `0` = no drop) using machine learning classification techniques based on work-habit, health, and workplace factors. The objective is to develop a reliable model that helps HR and managers flag at-risk employees early and offer supportive interventions.

## **Dataset**
- **Source:** Kaggle — Remote Work & Productivity Analytics Dataset
- **Records:** 50,000 rows (`0` duplicates, `0` missing values)
- **Original columns:** 15 (`employee_id` and `productivity_score` removed to prevent data leakage)
- **Clean shape before split:** 50,000 rows × 14 columns (13 predictors + 1 target)
- **Target variable:** `productivity_drop` (`0` = 49,272 / 98.54%, `1` = 728 / 1.46%)
- **Problem type:** Binary Classification
- **Train-test split:** 80:20 stratified (`40,000` train / `10,000` test; `24` encoded features after One-Hot Encoding)

[View dataset on Kaggle](https://www.kaggle.com/datasets/saitejabandaruin/remote-work-productivity-dataset-2025?resource=download)

## **Methodology**
- Data cleaning and preprocessing
- Exploratory data analysis
- Feature selection using RFECV, ANOVA F-test (`f_classif`), and Random Forest importance
- Model training and comparison
- Hyperparameter tuning using `GridSearchCV`
- Five-fold stratified cross-validation
- Model evaluation and threshold tuning

## **Selected Features**
The feature-selection step kept **4 key predictors**:
- `weekly_hours_worked`
- `tasks_completed`
- `sleep_hours_avg`
- `mental_health_score`

## **Model Performance**
| Model | CV ROC-AUC | Test ROC-AUC |
| :--- | :---: | :---: |
| **Logistic Regression** | 0.9809 | **0.9871** |
| Random Forest | 0.9806 | 0.9855 |
| Gradient Boosting | 0.9809 | 0.9855 |

All three models are shown after `GridSearchCV` optimization. CV ROC-AUC is the mean five-fold stratified validation score on the training data, while Test ROC-AUC is calculated on the held-out test set.

## **Best Model: Logistic Regression (`C=1`)**
| Metric | Result (Threshold = 0.50) | Result (Threshold = 0.30) |
| :--- | :---: | :---: |
| **Accuracy** | 0.9881 | — |
| **Precision** | 0.7547 | 0.5238 |
| **Recall** | 0.2740 | 0.5274 |
| **F1-score** | 0.4020 | 0.5256 |
| **ROC-AUC** | 0.9871 | 0.9871 |

Because productivity drops represent only 1.46% of the dataset, lowering the decision threshold from `0.50` to `0.30` nearly doubles Recall (`0.2740` → `0.5274`) and boosts F1-score (`0.4020` → `0.5256`) so fewer at-risk employees are missed.

## **Business Insights & Recommendations**
- `weekly_hours_worked`, `tasks_completed`, `sleep_hours_avg`, and `mental_health_score` are the strongest predictors of productivity drops.
- Managers can use **High** risk flags (`drop_prob > 0.65`) for quiet, supportive one-on-one chats rather than punishment.
- Teams should watch for consistent overtime, encourage employees to log off on time, and support better sleep and mental health routines.
- Using a lower alert cutoff (`0.30`) helps HR catch more at-risk employees early.

## **How to Run**
1. Download the `.ipynb` notebook and `.csv` dataset from this repository.
2. Open the notebook in Google Colab.
3. Upload the `.csv` dataset.
4. Select **Runtime > Run all**.

## **Limitations**
The dataset is a cross-sectional snapshot rather than a multi-month time series, so it captures statistical association rather than causation. It also omits workplace context such as team culture and project complexity. Predictions should support management decisions rather than replace human judgment.

## **AI Usage Disclosure**
I used AI tools (Gemini) as a learning aid for understanding classification concepts, structuring the Python pipeline, debugging code, and explaining library outputs (Pandas, Scikit-learn, Matplotlib). All final code runs, interpretations, business recommendations, and conclusions were reviewed, verified, and written in my own words.
