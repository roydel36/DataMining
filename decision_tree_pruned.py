"""
Decision Tree (pruned vs. unpruned) using the shared data_prep.py folds.

Run from the folder containing drug_consumption.csv and data_prep.py:
    python decision_tree_pruned.py

Saves:
    dt_results_pruned.csv    <- pull this one into the ensemble
    dt_results_unpruned.csv  <- baseline, for the overfitting comparison
    dt_confusion_matrix.png, dt_tree_visualization.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    precision_score, recall_score, f1_score,
)

from data_prep import dataset_setup, make_folds, get_fold

# ------------------------------------------------------------------
# 1. Shared data prep and folds (same as Chanel / the ensemble)
# ------------------------------------------------------------------
drug_data = pd.read_csv("drug_consumption.csv")
X_matrix, y_vector = dataset_setup(drug_data)
folds = make_folds(y_vector)

feature_names = ["Age", "Gender", "Education", "Country", "Ethnicity",
                 "Nscore", "Escore", "Oscore", "Ascore", "Cscore",
                 "Impulsive", "SS"]

print("X:", X_matrix.shape, "| non-users:", np.sum(y_vector == 0),
      "| users:", np.sum(y_vector == 1))


# ------------------------------------------------------------------
# 2. Helpers
# ------------------------------------------------------------------
def candidate_alphas(X_train, y_train, n=25):
    """Cost-complexity pruning path computed on the TRAINING data only,
    thinned to ~n values so the inner search stays fast."""
    path = DecisionTreeClassifier(random_state=42).cost_complexity_pruning_path(
        X_train, y_train)
    alphas = np.unique(path.ccp_alphas[:-1])   # drop the root-only alpha
    if len(alphas) > n:
        alphas = alphas[np.linspace(0, len(alphas) - 1, n).astype(int)]
    return alphas


def metrics_row(fold_no, model, X_train, y_train, X_test, y_test, alpha):
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred, labels=[0, 1]).ravel()
    return {
        "Fold": fold_no,
        "Training Accuracy": accuracy_score(y_train, y_train_pred),
        "Testing Accuracy": accuracy_score(y_test, y_test_pred),
        "Precision": precision_score(y_test, y_test_pred, zero_division=0),
        "Recall": recall_score(y_test, y_test_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_test_pred, zero_division=0),
        "Balanced Accuracy": balanced_accuracy_score(y_test, y_test_pred),
        "False Positive Rate": fp / (fp + tn) if (fp + tn) > 0 else 0,
        "False Negative Rate": fn / (fn + tp) if (fn + tp) > 0 else 0,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "ccp_alpha": alpha,
        "Leaves": model.get_n_leaves(),
    }


# ------------------------------------------------------------------
# 3. 5-fold CV: unpruned baseline and pruned model
#    Pruning strength (ccp_alpha) is chosen by an inner 5-fold CV that
#    only ever sees the training portion of the outer fold, so the
#    outer test fold stays untouched.
# ------------------------------------------------------------------
unpruned_results, pruned_results = [], []

for k in range(5):
    X_train, y_train, X_test, y_test = get_fold(X_matrix, y_vector, folds, k)

    # Unpruned baseline
    base = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
    unpruned_results.append(
        metrics_row(k + 1, base, X_train, y_train, X_test, y_test, 0.0))

    # Pruned: pick ccp_alpha with inner CV on the training data only
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid={"ccp_alpha": candidate_alphas(X_train, y_train)},
        scoring="accuracy",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_            # refit on all of X_train
    pruned_results.append(
        metrics_row(k + 1, best, X_train, y_train, X_test, y_test,
                    search.best_params_["ccp_alpha"]))

    print(f"Fold {k+1}: unpruned train/test = "
          f"{unpruned_results[-1]['Training Accuracy']:.3f}/"
          f"{unpruned_results[-1]['Testing Accuracy']:.3f}  |  "
          f"pruned train/test = "
          f"{pruned_results[-1]['Training Accuracy']:.3f}/"
          f"{pruned_results[-1]['Testing Accuracy']:.3f}  "
          f"(alpha={pruned_results[-1]['ccp_alpha']:.5f}, "
          f"leaves={pruned_results[-1]['Leaves']})")

unpruned_df = pd.DataFrame(unpruned_results)
pruned_df = pd.DataFrame(pruned_results)

unpruned_df.to_csv("dt_results_unpruned.csv", index=False)
pruned_df.to_csv("dt_results_pruned.csv", index=False)

# ------------------------------------------------------------------
# 4. Summary: does pruning close the train/test gap?
# ------------------------------------------------------------------
summary = pd.DataFrame({
    "Unpruned": unpruned_df.drop(columns="Fold").mean(),
    "Pruned": pruned_df.drop(columns="Fold").mean(),
})
print("\nAverage over 5 folds")
print(summary.round(4).to_string())

for name, df in [("Unpruned", unpruned_df), ("Pruned", pruned_df)]:
    gap = (df["Training Accuracy"] - df["Testing Accuracy"]).mean()
    print(f"{name} train-minus-test accuracy gap: {gap:.4f}")

# ------------------------------------------------------------------
# 5. Visuals
# ------------------------------------------------------------------
# Train vs test accuracy per fold, before and after pruning
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, df, title in [(axes[0], unpruned_df, "Unpruned"),
                      (axes[1], pruned_df, "Pruned")]:
    df.set_index("Fold")[["Training Accuracy", "Testing Accuracy"]].plot(
        kind="bar", ax=ax, color=["#E6CCFF", "#9370DB"])
    ax.set_title(f"Decision Tree ({title}): Training vs Testing Accuracy")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Cross-validation Fold")
    ax.tick_params(axis="x", rotation=0)
axes[0].set_ylabel("Accuracy")
plt.tight_layout()
plt.savefig("dt_train_vs_test.png", dpi=300, bbox_inches="tight")
plt.close()

# Overall (summed) confusion matrix for the pruned tree
cm = np.array([[pruned_df["TN"].sum(), pruned_df["FP"].sum()],
               [pruned_df["FN"].sum(), pruned_df["TP"].sum()]])
plt.figure(figsize=(7, 6))
plt.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=14)
plt.xticks([0, 1], ["Non-user (0)", "User (1)"])
plt.yticks([0, 1], ["Non-user (0)", "User (1)"])
plt.xlabel("Predicted Classification")
plt.ylabel("Actual Classification")
plt.title("Overall Pruned Decision Tree Confusion Matrix")
plt.colorbar(label="Number of observations")
plt.tight_layout()
plt.savefig("dt_confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

# Tree picture (display only): prune on all data with the same inner-CV recipe
full_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid={"ccp_alpha": candidate_alphas(X_matrix, y_vector)},
    scoring="accuracy",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1,
).fit(X_matrix, y_vector)

plt.figure(figsize=(24, 12))
plot_tree(full_search.best_estimator_, feature_names=feature_names,
          class_names=["Non-user (0)", "User (1)"], filled=True, rounded=True,
          max_depth=3, fontsize=9, impurity=False, proportion=True)
plt.title("Pruned Decision Tree (top levels shown; this fit is for display only)")
plt.tight_layout()
plt.savefig("dt_tree_visualization.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nSaved: dt_results_pruned.csv, dt_results_unpruned.csv, "
      "dt_train_vs_test.png, dt_confusion_matrix.png, dt_tree_visualization.png")
