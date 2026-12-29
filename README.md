# Employee Attrition Prediction Model (Week 4)

End-to-end supervised machine learning pipeline predicting employee attrition (`Is_Separated`) using **3,000 validated HR records** (`HR_clean_dataset`, 41 columns) in Python (`scikit-learn`).

## Model Performance Comparison (Test Set, n = 600)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Selected)** | **0.6650** | **0.6667** | 0.6906 | 0.6784 | **0.7030** |
| Decision Tree (`max_depth=5`) | 0.6583 | 0.6466 | 0.7329 | 0.6870 | 0.7015 |
| Random Forest (`n=200, depth=8`) | 0.6483 | 0.6250 | **0.7818** | **0.6946** | 0.6903 |

## Repository Contents
* `hr_attrition_model.py` — Complete preprocessing, training, evaluation, and plotting script (excludes leakage columns like `ExitDate`, `TerminationType`, `EmployeeStatus`).
* `hr_attrition_model.pkl` — Serialized best-performing Logistic Regression pipeline (`ROC-AUC: 0.7030`).
* `w4_roc_curves.png` — ROC curve comparison against the random baseline.
* `w4_confusion_matrix.png` — Confusion matrix for Logistic Regression.
* `w4_feature_importance.png` — Top 10 predictive features from Random Forest.
* `HR_Predictive_Analytics_Report.docx` — Comprehensive methodology, evaluation, and HR recommendations report.
