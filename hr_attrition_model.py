import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay
)

# 1. Load cleaned dataset from Week 2/3
df = pd.read_excel("HR_Statistical_Analysis.xlsx", sheet_name="HR_clean_dataset")
print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# 2. Select predictive features (EXCLUDE leakage columns like ExitDate, TerminationType, EmployeeStatus!)
num_features = [
    "Tenure_Years", "Age_at_Hire", "Current Employee Rating",
    "Engagement Score", "Satisfaction Score", "Work-Life Balance Score",
    "Training Duration(Days)", "Training Cost"
]
cat_features = ["DepartmentType", "Performance Score"]

# Keep only columns present in the sheet
num_features = [c for c in num_features if c in df.columns]
cat_features = [c for c in cat_features if c in df.columns]

X = df[num_features + cat_features].copy()
y = df["Is_Separated"].astype(int)

# 3. Stratified 80/20 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Preprocessing Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
    ]
)

# 5. Train & Compare 3 Models
models = {
    "Logistic Regression": Pipeline([
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ]),
    "Decision Tree": Pipeline([
        ("prep", preprocessor),
        ("clf", DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=42))
    ]),
    "Random Forest": Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42))
    ])
}

results = []
plt.figure(figsize=(7, 5), dpi=150)

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_prob)
    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1-Score": round(f1_score(y_test, y_pred), 4),
        "ROC-AUC": round(auc, 4)
    })

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline (AUC = 0.500)")
plt.title("ROC Curve Comparison — Employee Attrition Prediction", fontweight="bold", color="#0F2942")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("w4_roc_curves.png", dpi=300)
plt.close()

results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
print("\n=== Model Performance Comparison (Test Set, n=600) ===")
print(results_df.to_string(index=False))

# 6. Confusion Matrix for Best Model
best_name = results_df.iloc[0]["Model"]
best_model = models[best_name]
y_pred_best = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred_best)
fig, ax = plt.subplots(figsize=(5.5, 4.2), dpi=150)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Retained (0)", "Separated (1)"])
disp.plot(cmap="Blues", ax=ax, colorbar=False)
ax.set_title(f"Confusion Matrix — {best_name}", fontweight="bold", color="#0F2942")
plt.tight_layout()
plt.savefig("w4_confusion_matrix.png", dpi=300)
plt.close()

# 7. Feature Importance Chart (Random Forest)
rf_pipe = models["Random Forest"]
ohe_cols = rf_pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(cat_features)
all_features = num_features + list(ohe_cols)
importances = rf_pipe.named_steps["clf"].feature_importances_

fi_df = (
    pd.DataFrame({"Feature": all_features, "Importance": importances})
    .sort_values("Importance", ascending=False)
    .head(10)
)

plt.figure(figsize=(7, 4.5), dpi=150)
plt.barh(fi_df["Feature"][::-1], fi_df["Importance"][::-1], color="#0D9488")
plt.title("Top 10 Features Driving Employee Attrition (Random Forest)", fontweight="bold", color="#0F2942")
plt.xlabel("Feature Importance Score")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("w4_feature_importance.png", dpi=300)
plt.close()

# 8. Save Final Trained Model
joblib.dump(best_model, "hr_attrition_model.pkl")
print(f"\nDone! Saved best model ({best_name}) -> hr_attrition_model.pkl")
print("Generated charts: w4_roc_curves.png, w4_confusion_matrix.png, w4_feature_importance.png")