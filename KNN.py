import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score

from data_prep import dataset_setup, make_folds, get_fold

onehot_columns = [3, 4]
scaled_columns = [0, 1, 2, 5, 6, 7, 8, 9, 10, 11]

k_values = list(range(1, 52, 2))

def make_knn_model(k, use_onehot=True):
    if use_onehot:
        preprocessing = ColumnTransformer([
            ("onehot", OneHotEncoder(handle_unknown="ignore"), onehot_columns),
            ("scale", StandardScaler(), scaled_columns)
        ])
    else:
        preprocessing = StandardScaler()

    model = Pipeline([
        ("prep", preprocessing),
        ("knn", KNeighborsClassifier(n_neighbors=k))
    ])
    return model


def choose_k(X_train, y_train, use_onehot=True):
    inner_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    validation_scores = []
    for k in k_values:
        scores = cross_val_score(make_knn_model(k, use_onehot), X_train, y_train, cv=inner_folds)
        validation_scores.append(scores.mean())

    best_k = k_values[np.argmax(validation_scores)]
    return best_k, validation_scores


def train_knn(X_train, y_train):
    best_k, validation_scores = choose_k(X_train, y_train)
    model = make_knn_model(best_k)
    model.fit(X_train, y_train)
    return model


if __name__ == "__main__":

    data = pd.read_csv("drug_consumption.csv")
    X_matrix, y_vector = dataset_setup(data)
    folds = make_folds(y_vector)

    results = []

    for fold in range(5):
        X_train, y_train, X_test, y_test = get_fold(X_matrix, y_vector, folds, fold)

        knn_model = train_knn(X_train, y_train)
        best_k = knn_model.named_steps["knn"].n_neighbors

        y_train_pred = knn_model.predict(X_train)
        y_test_pred = knn_model.predict(X_test)

        tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred, labels=[0, 1]).ravel()

        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)

        results.append({
            "Fold": fold + 1,
            "Best K": best_k,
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
            "TP": tp
        })

        print("Fold", fold + 1, "| best K =", best_k,
              "| training accuracy =", round(train_accuracy, 4),
              "| testing accuracy =", round(test_accuracy, 4))

    results_df = pd.DataFrame(results)
    results_df.to_csv("knn_results.csv", index=False)

    print("\nCROSS-VALIDATION RESULTS:")
    print(results_df.round(4).to_string(index=False))

    print("\nAVERAGE PERFORMANCE:")
    print(results_df.drop(columns=["Fold", "Best K"]).mean().round(4).to_string())


    no_onehot_accuracies = []

    for fold in range(5):
        X_train, y_train, X_test, y_test = get_fold(X_matrix, y_vector, folds, fold)

        best_k, validation_scores = choose_k(X_train, y_train, use_onehot=False)
        model = make_knn_model(best_k, use_onehot=False)
        model.fit(X_train, y_train)

        no_onehot_accuracies.append(accuracy_score(y_test, model.predict(X_test)))

    print("\nAverage testing accuracy WITH one-hot encoding:   ", round(results_df["Testing Accuracy"].mean(), 4))
    print("Average testing accuracy WITHOUT one-hot encoding:", round(np.mean(no_onehot_accuracies), 4))


    X_train, y_train, X_test, y_test = get_fold(X_matrix, y_vector, folds, 0)
    best_k, validation_scores = choose_k(X_train, y_train)

    plt.figure(figsize=(9, 5))
    plt.plot(k_values, validation_scores, marker="o", color="#9370DB")
    plt.axvline(best_k, color="gray", linestyle="--", label="Best K = " + str(best_k))
    plt.title("KNN: Validation Accuracy for Each K (Fold 1)")
    plt.xlabel("K (number of neighbors)")
    plt.ylabel("Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("knn_validation_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close()


    results_df.set_index("Fold")[["Training Accuracy", "Testing Accuracy"]].plot(
        kind="bar", figsize=(9, 5), color=["#E6CCFF", "#9370DB"])
    plt.title("KNN: Training vs Testing Accuracy")
    plt.xlabel("Cross-validation Fold")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("knn_train_vs_test.png", dpi=300, bbox_inches="tight")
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
    plt.title("Overall KNN Confusion Matrix")
    plt.colorbar(label="Number of observations")
    plt.tight_layout()
    plt.savefig("knn_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("\nSaved: knn_results.csv, knn_validation_accuracy.png, knn_train_vs_test.png, knn_confusion_matrix.png")
