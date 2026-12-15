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


def candidate_alphas(X_train, y_train, n=25):
    path = DecisionTreeClassifier(random_state=42).cost_complexity_pruning_path(
        X_train, y_train)
    alphas = np.unique(path.ccp_alphas[:-1])   
    if len(alphas) > n:
        alphas = alphas[np.linspace(0, len(alphas) - 1, n).astype(int)]
    return alphas


def train_decision_tree(X_train, y_train):
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid={"ccp_alpha": candidate_alphas(X_train, y_train)},
        scoring="accuracy",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_           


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


if __name__ == "__main__":

    drug_data = pd.read_csv("drug_consumption.csv")
    X_matrix, y_vector = dataset_setup(drug_data)
    folds = make_folds(y_vector)

    feature_names = ["Age", "Gender", "Education", "Country", "Ethnicity",
                     "Nscore", "Escore", "Oscore", "Ascore", "Cscore",
                     "Impulsive", "SS"]

    print("X:", X_matrix.shape, "| non-users:", np.sum(y_vector == 0),
          "| users:", np.sum(y_vector == 1))

    unpruned_results, pruned_results = [], []

    for k in range(5):
        X_train, y_train, X_test, y_test = get_fold(X_matrix, y_vector, folds, k)

        base = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
        unpruned_results.append(
            metrics_row(k + 1, base, X_train, y_train, X_test, y_test, 0.0))

        best = train_decision_tree(X_train, y_train)
        pruned_results.append(
            metrics_row(k + 1, best, X_train, y_train, X_test, y_test,
                        best.ccp_alpha))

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

    summary = pd.DataFrame({
        "Unpruned": unpruned_df.drop(columns="Fold").mean(),
        "Pruned": pruned_df.drop(columns="Fold").mean(),
    })
    print("\nAverage over 5 folds")
    print(summary.round(4).to_string())

    for name, df in [("Unpruned", unpruned_df), ("Pruned", pruned_df)]:
        gap = (df["Training Accuracy"] - df["Testing Accuracy"]).mean()
        print(f"{name} train-minus-test accuracy gap: {gap:.4f}")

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

    # Line graphs: training vs testing accuracy across folds
    for df, title, fname in [
        (pruned_df, "Pruned Decision Tree", "dt_train_vs_test_line_pruned.png"),
        (unpruned_df, "Unpruned Decision Tree", "dt_train_vs_test_line_unpruned.png"),
    ]:
        plt.figure(figsize=(9, 5))
        plt.plot(df["Fold"], df["Training Accuracy"] * 100, marker="o",
                 linewidth=2, color="#CCCCFF", label="Training Accuracy")
        plt.plot(df["Fold"], df["Testing Accuracy"] * 100, marker="o",
                 linewidth=2, color="#9370DB", label="Testing Accuracy")
        plt.title(f"{title}: Training vs Testing Accuracy")
        plt.xlabel("Cross-Validation Fold")
        plt.ylabel("Accuracy (%)")
        plt.xticks([1, 2, 3, 4, 5])
        plt.ylim(0, 100)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(fname, dpi=300, bbox_inches="tight")
        plt.close()

    # Bar graph: average classification performance of the pruned tree
    metrics = ["Testing Accuracy", "Precision", "Recall", "F1-Score", "Balanced Accuracy"]
    metric_averages = pruned_df[metrics].mean() * 100

    plt.figure(figsize=(10, 6))
    bars = plt.bar(metric_averages.index, metric_averages.values, color="#8FAADC")
    plt.title("Average Decision Tree Classification Performance")
    plt.ylabel("Performance (%)")
    plt.ylim(0, 100)
    plt.xticks(rotation=25, ha="right")
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{bar.get_height():.2f}%", ha="center")
    plt.tight_layout()
    plt.savefig("dt_average_performance.png", dpi=300, bbox_inches="tight")
    plt.close()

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

    display_tree = train_decision_tree(X_matrix, y_vector)

    plt.figure(figsize=(24, 12))
    plot_tree(display_tree, feature_names=feature_names,
              class_names=["Non-user (0)", "User (1)"], filled=True, rounded=True,
              max_depth=3, fontsize=9, impurity=False, proportion=True)
    plt.title("Pruned Decision Tree (top levels shown; this fit is for display only)")
    plt.tight_layout()
    plt.savefig("dt_tree_visualization.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("\nFull-data pruned tree: depth =", display_tree.get_depth(),
          "| leaves =", display_tree.get_n_leaves(),
          "| ccp_alpha =", round(display_tree.ccp_alpha, 5))

    # Full pruned tree diagram (small enough to show in full)
    plt.figure(figsize=(26, 13))
    plot_tree(display_tree, feature_names=feature_names,
              class_names=["Non-user (0)", "User (1)"], filled=True, rounded=True,
              fontsize=10, impurity=False, proportion=True)
    plt.title("Pruned Decision Tree (fit on all data for display; "
              "performance metrics come from 5-fold CV)")
    plt.tight_layout()
    plt.savefig("dt_tree_full.png", dpi=300, bbox_inches="tight")
    plt.close()

    # First 4 levels only (root + 3 more); max_depth limits what is DISPLAYED
    plt.figure(figsize=(22, 10))
    plot_tree(display_tree, feature_names=feature_names,
              class_names=["Non-user (0)", "User (1)"], filled=True, rounded=True,
              max_depth=3, fontsize=11, impurity=False, proportion=True)
    plt.title("Pruned Decision Tree: First 4 Levels\n"
              "(display only; the full pruned tree continues deeper)")
    plt.tight_layout()
    plt.savefig("dt_tree_first_4_levels.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Feature importance bar chart (Gini importance of the pruned tree)
    importances = pd.Series(display_tree.feature_importances_ * 100,
                            index=feature_names).sort_values()
    print("\nFeature importance (%):")
    print(importances.sort_values(ascending=False).round(2).to_string())

    plt.figure(figsize=(10, 6))
    bars = plt.barh(importances.index, importances.values, color="#8FAADC")
    plt.title("Pruned Decision Tree Feature Importance")
    plt.xlabel("Importance (% of total impurity reduction)")
    plt.ylabel("Attribute")
    for bar in bars:
        plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 f"{bar.get_width():.1f}%", va="center")
    plt.xlim(0, max(importances.values) + 8)
    plt.tight_layout()
    plt.savefig("dt_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("\nSaved: dt_results_pruned.csv, dt_results_unpruned.csv, "
          "dt_train_vs_test.png, dt_confusion_matrix.png, dt_tree_visualization.png, "
          "dt_train_vs_test_line_pruned.png, dt_train_vs_test_line_unpruned.png, "
          "dt_average_performance.png, dt_tree_full.png, "
          "dt_tree_first_4_levels.png, dt_feature_importance.png")
