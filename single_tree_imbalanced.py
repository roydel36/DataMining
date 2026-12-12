"""
Single Decision Tree with class-imbalance handling
Dataset: drug_consumption.csv

Install dependencies:
    pip install pandas scikit-learn matplotlib

Place this script in the same folder as drug_consumption.csv.
Run:
    python single_tree_imbalanced.py
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# 1. Load the dataset
df = pd.read_csv("drug_consumption.csv")

# 2. Select the 12 predictor features (ID and all other drug targets excluded)
feature_columns = [
    "Age", "Gender", "Education", "Country", "Ethnicity",
    "Nscore", "Escore", "Oscore", "Ascore", "Cscore",
    "Impulsive", "SS"
]

X = df[feature_columns].copy()

# 3. Convert Cannabis from seven classes to a binary target:
#    CL0 = 0 (never used)
#    CL1-CL6 = 1 (reported cannabis use)
y = (df["Cannabis"] != "CL0").astype(int)

print("Number of rows:", len(df))
print("Number of input features:", X.shape[1])
print("\nTarget distribution:")
print(y.value_counts().sort_index().rename(
    index={0: "Non-user (0)", 1: "User (1)"}
))
print("\nTarget percentages:")
print((y.value_counts(normalize=True).sort_index() * 100).round(2))

# 4. Create a single Decision Tree with imbalance handling.
#    'balanced' automatically gives greater weight to the minority class.
model = DecisionTreeClassifier(
    class_weight="balanced",
    random_state=42
)

# 5. Set up stratified 10-fold cross-validation.
#    Stratification keeps the class proportions approximately similar
#    in each fold.
cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
}

# 6. Evaluate the model across the 10 folds.
results = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=scoring,
    n_jobs=-1
)

print("\n10-Fold Cross-Validation Results")
print("--------------------------------")
for metric in scoring:
    fold_scores = results[f"test_{metric}"]
    print(
        f"{metric.replace('_', ' ').title():20s}: "
        f"{fold_scores.mean():.4f} "
        f"(standard deviation: {fold_scores.std():.4f})"
    )

# 7. Generate out-of-fold predictions for the classification report
#    and confusion matrix. Each row is predicted by a model that did
#    not train on that row.
y_pred = cross_val_predict(
    model,
    X,
    y,
    cv=cv,
    n_jobs=-1
)

print("\nClassification Report")
print("---------------------")
print(classification_report(
    y,
    y_pred,
    labels=[0, 1],
    target_names=["Non-user (0)", "User (1)"],
    zero_division=0
))

cm = confusion_matrix(y, y_pred, labels=[0, 1])
print("Confusion Matrix")
print("----------------")
print(cm)
print("Rows = actual classes; columns = predicted classes.")
print("Class order: Non-user (0), User (1).")

# 8. Display the confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Non-user", "User"]
)
display.plot(values_format="d")
plt.title("Single Decision Tree - Class-Weighted")
plt.tight_layout()
plt.show()
