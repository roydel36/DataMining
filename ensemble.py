import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score

from data_prep import dataset_setup, make_folds, get_fold
from KNN import train_knn
from decision_tree_pruned import train_decision_tree
from Naive_Bayes_clean_version import train_naive_bayes


def majority_vote(knn_pred, dt_pred, nb_pred):
    votes = knn_pred + dt_pred + nb_pred
    return (votes >= 2).astype(int)


if __name__ == "__main__":

    data = pd.read_csv("drug_consumption.csv")
    X_matrix, y_vector = dataset_setup(data)
    folds = make_folds(y_vector)

    results = []

    for fold in range(5):
        X_train, y_train, X_test, y_test = get_fold(X_matrix, y_vector, folds, fold)

        knn_model = train_knn(X_train, y_train)
        dt_model = train_decision_tree(X_train, y_train)
        nb_model = train_naive_bayes(X_train, y_train)

        knn_train_pred = knn_model.predict(X_train)
        dt_train_pred = dt_model.predict(X_train)
        nb_train_pred = nb_model.predict(X_train)

        knn_test_pred = knn_model.predict(X_test)
        dt_test_pred = dt_model.predict(X_test)
        nb_test_pred = nb_model.predict(X_test)

        y_train_pred = majority_vote(knn_train_pred, dt_train_pred, nb_train_pred)
        y_test_pred = majority_vote(knn_test_pred, dt_test_pred, nb_test_pred)

        tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred, labels=[0, 1]).ravel()

        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)

        all_agree = (knn_test_pred == dt_test_pred) & (dt_test_pred == nb_test_pred)

        results.append({
            "Fold": fold + 1,
            "Training Accuracy": train_accuracy,
            "Testing Accuracy": test_accuracy,
            "Precision": precision_score(y_test, y_test_pred),
            "Recall": recall_score(y_test, y_test_pred),
            "F1-Score": f1_score(y_test, y_test_pred),
            "Balanced Accuracy": balanced_accuracy_score(y_test, y_test_pred),
            "False Positive Rate": fp / (fp + tn),
            "False Negative Rate": fn / (fn + tp),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "KNN Testing Accuracy": accuracy_score(y_test, knn_test_pred),
            "Decision Tree Testing Accuracy": accuracy_score(y_test, dt_test_pred),
            "Naive Bayes Testing Accuracy": accuracy_score(y_test, nb_test_pred),
            "All 3 Models Agree": np.mean(all_agree)
        })

        print("Fold", fold + 1,
              "| KNN =", round(accuracy_score(y_test, knn_test_pred), 4),
              "| Decision Tree =", round(accuracy_score(y_test, dt_test_pred), 4),
              "| Naive Bayes =", round(accuracy_score(y_test, nb_test_pred), 4),
              "| Ensemble =", round(test_accuracy, 4))

    results_df = pd.DataFrame(results)
    results_df.to_csv("ensemble_results.csv", index=False)

    print("\nCROSS-VALIDATION RESULTS:")
    print(results_df.round(4).to_string(index=False))

    print("\nAVERAGE PERFORMANCE:")
    print(results_df.drop(columns=["Fold"]).mean().round(4).to_string())


    comparison = pd.DataFrame({
        "Model": ["KNN", "Decision Tree", "Naive Bayes", "Ensemble (Majority Vote)"],
        "Average Testing Accuracy": [
            results_df["KNN Testing Accuracy"].mean(),
            results_df["Decision Tree Testing Accuracy"].mean(),
            results_df["Naive Bayes Testing Accuracy"].mean(),
            results_df["Testing Accuracy"].mean()
        ]
    })

    print("\nMODEL COMPARISON:")
    print(comparison.round(4).to_string(index=False))


    plt.figure(figsize=(9, 5))
    bars = plt.bar(comparison["Model"], comparison["Average Testing Accuracy"] * 100,
                   color=["#CCCCFF", "#CCCCFF", "#CCCCFF", "#9370DB"])
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 str(round(bar.get_height(), 2)) + "%", ha="center")
    plt.title("Average Testing Accuracy: Individual Models vs Ensemble")
    plt.ylabel("Testing Accuracy (%)")
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig("ensemble_model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()


    results_df.set_index("Fold")[["Training Accuracy", "Testing Accuracy"]].plot(
        kind="bar", figsize=(9, 5), color=["#E6CCFF", "#9370DB"])
    plt.title("Ensemble: Training vs Testing Accuracy")
    plt.xlabel("Cross-validation Fold")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("ensemble_train_vs_test.png", dpi=300, bbox_inches="tight")
    plt.close()


    cm = np.array([[results_df["TN"].sum(), results_df["FP"].sum()],
                   [results_df["FN"].sum(), results_df["TP"].sum()]])

    plt.figure(figsize=(7, 6))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=14)
    plt.xticks([0, 1], ["Non-user (0)", "User (1)"])
    plt.yticks([0, 1], ["Non-user (0)", "User (1)"])
    plt.xlabel("Predicted Classification")
    plt.ylabel("Actual Classification")
    plt.title("Overall Ensemble Confusion Matrix")
    plt.colorbar(label="Number of observations")
    plt.tight_layout()
    plt.savefig("ensemble_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("\nSaved: ensemble_results.csv, ensemble_model_comparison.png, "
          "ensemble_train_vs_test.png, ensemble_confusion_matrix.png")