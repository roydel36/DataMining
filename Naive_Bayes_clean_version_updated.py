import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from data_prep import dataset_setup, make_folds, get_fold

from sklearn.preprocessing import OrdinalEncoder
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

categorical_indices = [0, 1, 2, 3, 4]
continuous_indices = [5, 6, 7, 8, 9, 10, 11]

class MixedNaiveBayes:

    def fit(self, X_train, y_train):

        X_train_cat = X_train[:, categorical_indices]
        X_train_cont = X_train[:, continuous_indices]

        self.encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )

        X_train_cat = self.encoder.fit_transform(
            X_train_cat
        ).astype(int) + 1

        self.cat_model = CategoricalNB(
            alpha=1.0,
            min_categories=[
                len(categories) + 1
                for categories in self.encoder.categories_
            ]
        )
        self.gauss_model = GaussianNB()

        self.cat_model.fit(X_train_cat, y_train)
        self.gauss_model.fit(X_train_cont, y_train)

        cat_prior = np.exp(self.cat_model.class_log_prior_)
        gauss_prior = self.gauss_model.class_prior_

        assert np.allclose(cat_prior, gauss_prior)

        return self

    def predict(self, X):

        X_cat = self.encoder.transform(
            X[:, categorical_indices]
        ).astype(int) + 1
        X_cont = X[:, continuous_indices]

        cat_log = self.cat_model.predict_log_proba(X_cat)
        gauss_log = self.gauss_model.predict_log_proba(X_cont)

        prior = self.cat_model.class_log_prior_

        mixed_log_scores = cat_log + gauss_log - prior

        return self.cat_model.classes_[
            np.argmax(mixed_log_scores, axis=1)
        ]

def train_naive_bayes(X_train, y_train):
    return MixedNaiveBayes().fit(X_train, y_train)

if __name__ == "__main__":

    drug_data = pd.read_csv("drug_consumption.csv")
    print(drug_data.head())

    X_matrix, y_vector = dataset_setup(drug_data)

    print(X_matrix[:5])
    print(y_vector[:5])

    print("Processed X dimensions:", X_matrix.shape) 
    print("Processed y dimensions:", y_vector.shape)  

    print("Number of non-users:", np.sum(y_vector == 0))  
    print("Number of users:", np.sum(y_vector == 1))     
    print("Total observations:", len(y_vector))          

    predictor_data = drug_data[
        drug_data["Semer"] == "CL0"
    ].drop(columns=[
        "ID", "Alcohol", "Amphet", "Amyl", "Benzos",
        "Caff", "Cannabis", "Choc", "Coke", "Crack",
        "Ecstasy", "Heroin", "Ketamine", "Legalh",
        "LSD", "Meth", "Mushrooms", "Nicotine",
        "Semer", "VSA"
    ])

    print("Predictor data dimensions:", predictor_data.shape)
    print("X_matrix dimensions:", X_matrix.shape)
    folds = make_folds(y_vector)

    results = []

    for k in range(5):

        print(f"\n========== FOLD {k + 1} ==========")

        X_train, y_train, X_test, y_test = get_fold(
            X_matrix, y_vector, folds, k
        )

        nb_model = train_naive_bayes(X_train, y_train)

        print("Categorical priors:", np.exp(nb_model.cat_model.class_log_prior_))
        print("Gaussian priors:", nb_model.gauss_model.class_prior_)

        y_train_pred = nb_model.predict(X_train)
        y_test_pred = nb_model.predict(X_test)

        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)

        tn, fp, fn, tp = confusion_matrix(
            y_test, y_test_pred, labels=[0, 1]
        ).ravel()

        precision = precision_score(y_test, y_test_pred, zero_division=0)
        recall = recall_score(y_test, y_test_pred, zero_division=0)
        f1 = f1_score(y_test, y_test_pred, zero_division=0)

        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

        results.append({
            "Fold": k + 1,
            "Training Accuracy": train_accuracy,
            "Testing Accuracy": test_accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Balanced Accuracy": balanced_accuracy_score(y_test, y_test_pred),
            "False Positive Rate": fpr,
            "False Negative Rate": fnr,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

        print("Training accuracy:", round(train_accuracy, 4))
        print("Testing accuracy:", round(test_accuracy, 4))
        print("Confusion matrix:")
        print(np.array([[tn, fp], [fn, tp]]))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1-score:", round(f1, 4))
        print("False positive rate:", round(fpr, 4))
        print("False negative rate:", round(fnr, 4))

    results_df = pd.DataFrame(results)

    print("\n========== CROSS-VALIDATION RESULTS ==========")
    print(results_df)

    print("\nAVERAGE PERFORMANCE:")
    print(results_df.drop(columns="Fold").mean())

    results_df.set_index("Fold")[
        ["Training Accuracy", "Testing Accuracy"]
    ].plot(
        kind="bar",
        figsize=(9, 5),
        color=["#E6CCFF", "#9370DB"]
    )

    plt.title("Training vs Testing Accuracy")
    plt.xlabel("Cross-validation Fold")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_vs_testing_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9, 5))

    plt.plot(
        results_df["Fold"],
        results_df["Training Accuracy"] * 100,
        marker="o",
        linewidth=2,
        color="#CCCCFF",
        label="Training Accuracy"
    )

    plt.plot(
        results_df["Fold"],
        results_df["Testing Accuracy"] * 100,
        marker="o",
        linewidth=2,
        color="#9370DB",
        label="Testing Accuracy"
    )

    plt.title("Naive Bayes: Training vs Testing Accuracy")
    plt.xlabel("Cross-Validation Fold")
    plt.ylabel("Accuracy (%)")

    plt.xticks([1, 2, 3, 4, 5])
    plt.ylim(0, 100)

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("NB_training_vs_testing_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close()

    metrics = [
        "Testing Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "Balanced Accuracy"
    ]

    metric_averages = results_df[metrics].mean() * 100

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        metric_averages.index,
        metric_averages.values,
        color="#8FAADC"
    )

    plt.title("Average Naive Bayes Classification Performance")
    plt.ylabel("Performance (%)")
    plt.ylim(0, 100)

    plt.xticks(rotation=25, ha="right")

    for bar in bars:
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{bar.get_height():.2f}%",
            ha="center"
        )

    plt.tight_layout()
    plt.savefig("Avg_NB_classification_performance.png", dpi=300, bbox_inches="tight")
    plt.close()

    total_tn = results_df["TN"].sum()
    total_fp = results_df["FP"].sum()
    total_fn = results_df["FN"].sum()
    total_tp = results_df["TP"].sum()

    overall_cm = np.array([
        [total_tn, total_fp],
        [total_fn, total_tp]
    ])

    plt.figure(figsize=(7, 6))

    plt.imshow(overall_cm, cmap="Blues", vmin=0, vmax=1000)

    plt.title("Overall Naive Bayes Confusion Matrix")
    plt.xlabel("Predicted Classification")
    plt.ylabel("Actual Classification")

    plt.xticks([0, 1], ["Non-user (0)", "User (1)"])
    plt.yticks([0, 1], ["Non-user (0)", "User (1)"])

    for i in range(2):
        for j in range(2):
            plt.text(
                j, i,
                f"{int(overall_cm[i, j])}",
                ha="center",
                va="center",
                color="black",
                fontsize=14
            )

    plt.colorbar(label="Number of observations")
    plt.tight_layout()
    plt.savefig("NB_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()

    category_labels = {

        "Age": {
            -0.95197: "18-24",
            -0.07854: "25-34",
             0.49788: "35-44",
             1.09449: "45-54",
             1.82213: "55-64",
             2.59171: "65+"
        },

        "Gender": {
             0.48246: "Female",
            -0.48246: "Male"
        },

        "Education": {
            -2.43591: "Left school before 16 years",
            -1.73790: "Left school at 16 years",
            -1.43719: "Left school at 17 years",
            -1.22751: "Left school at 18 years",
            -0.61113: "Some college/university, no degree",
            -0.05921: "Professional certificate/diploma",
             0.45468: "University degree",
             1.16365: "Masters degree",
             1.98437: "Doctorate degree"
        },

        "Country": {
            -0.09765: "Australia",
             0.24923: "Canada",
            -0.46841: "New Zealand",
            -0.28519: "Other",
             0.21128: "Republic of Ireland",
             0.96082: "UK",
            -0.57009: "USA"
        },

        "Ethnicity": {
            -0.50212: "Asian",
            -1.10702: "Black",
             1.90725: "Mixed-Black/Asian",
             0.12600: "Mixed-White/Asian",
            -0.22166: "Mixed-White/Black",
             0.11440: "Other",
            -0.31685: "White"
        }
    }
    categorical_variables = [
        "Age",
        "Gender",
        "Education",
        "Country",
        "Ethnicity"
    ]

    categorical_data = predictor_data[categorical_variables].copy()
    categorical_data["Cannabis"] = y_vector

    alpha = 1.0

    for variable in categorical_variables:

        print(f"\n========== {variable} ==========")

        counts = pd.crosstab(
            categorical_data[variable],
            categorical_data["Cannabis"]
        )

        counts = counts.reindex(columns=[0, 1], fill_value=0)

        q = categorical_data[variable].nunique()

        class_totals = categorical_data["Cannabis"].value_counts()

        probabilities = (
            counts + alpha
        ).div(
            class_totals + alpha * q,
            axis=1
        )
        table = pd.DataFrame({
            "Non-users (Count)": counts[0],
            "Users (Count)": counts[1],
            "P(Value | Non-user)": probabilities[0],
            "P(Value | User)": probabilities[1]
        })

        table = table.rename(
            index=category_labels[variable]
        )

        print(table.round(4).to_string())


    for variable in categorical_variables:

        counts = pd.crosstab(
            categorical_data[variable],
            categorical_data["Cannabis"]
        ).reindex(columns=[0, 1], fill_value=0)

        q = categorical_data[variable].nunique()

        class_totals = categorical_data["Cannabis"].value_counts()

        probabilities = (
            counts + alpha
        ).div(
            class_totals + alpha * q,
            axis=1
        )
        probabilities = probabilities.rename(
            index=category_labels[variable]
        )

        ax = probabilities.plot(
            kind="bar",
            figsize=(10, 5),
            color=["#ADD8E6", "#7986CB"],
            width=0.8
        )

        plt.title(
            f"Conditional Probability Distribution: {variable}"
        )

        plt.xlabel(variable)
        plt.ylabel("Conditional Probability")

        plt.legend(
            ["Non-users (Class 0)", "Users (Class 1)"]
        )

        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(f"Conditional_Prob_Distrib_{variable}.png", dpi=300, bbox_inches="tight")
        plt.close()



    continuous_variables = [
        "Nscore",
        "Escore",
        "Oscore",
        "Ascore",
        "Cscore",
        "Impulsive",
        "SS"
    ]

    continuous_data = predictor_data[continuous_variables].copy()
    continuous_data["Cannabis"] = y_vector

    comparison = []

    for variable in continuous_variables:

        non_user = continuous_data[
            continuous_data["Cannabis"] == 0
        ][variable]

        user = continuous_data[
            continuous_data["Cannabis"] == 1
        ][variable]

        comparison.append({
            "Variable": variable,
            "Non-user Mean": non_user.mean(),
            "User Mean": user.mean(),
            "Non-user SD": non_user.std(),
            "User SD": user.std(),
            "Mean Difference (User - Non-user)": (
                user.mean() - non_user.mean()
            )
        })

    gaussian_comparison = pd.DataFrame(comparison)

    print("\n========== GAUSSIAN COMPARISON ==========")
    print(gaussian_comparison.round(4).to_string(index=False))

    from scipy.stats import norm

    continuous_variables = [
        "Nscore", "Escore", "Oscore",
        "Ascore", "Cscore", "Impulsive", "SS"
    ]

    for variable in continuous_variables:

        plt.figure(figsize=(9, 5))

        x_values = np.linspace(
            continuous_data[variable].min(),
            continuous_data[variable].max(),
            300
        )

        for class_value, color, label in [
            (0, "#4169E1", "Non-users"),
            (1, "#8A2BE2", "Users")
        ]:

            values = continuous_data.loc[
                continuous_data["Cannabis"] == class_value,
                variable
            ]


            plt.hist(
                values,
                bins=25,
                density=True,
                alpha=0.25,
                color=color,
                label=f"{label} (Histogram)"
            )


            mean = values.mean()
            std = values.std(ddof=1)

    
            plt.plot(
                x_values,
                norm.pdf(x_values, mean, std),
                color=color,
                linewidth=2,
                label=f"{label} (Gaussian fit)"
            )

        plt.title(
            f"{variable}: Distribution by Cannabis Classification"
        )

        plt.xlabel(variable)
        plt.ylabel("Probability Density")

        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{variable}_Distrib_Cannabis_Class.png", dpi=300, bbox_inches="tight")
        plt.close()



    plt.figure(figsize=(10, 5))

    colors = [
        "#ADD8E6" if value > 0 else "#8A2BE2"
        for value in gaussian_comparison[
            "Mean Difference (User - Non-user)"
        ]
    ]

    plt.barh(
        gaussian_comparison["Variable"],
        gaussian_comparison[
            "Mean Difference (User - Non-user)"
        ],
        color=colors
    )

    plt.axvline(0, color="black", linewidth=0.8)

    plt.title("Mean Differences Between Cannabis Users and Non-users")
    plt.xlabel("Mean Difference (User - Non-user)")
    plt.ylabel("Continuous Predictor")

    plt.tight_layout()
    plt.savefig("Mean_Diff_Users_NonUsers.png", dpi=300, bbox_inches="tight")
    plt.close()
    
    print("\nSaved: training_vs_testing_accuracy.png, NB_training_vs_testing_accuracy.png, "
          " Avg_NB_classification_performance.png, NB_confusion_matrix.png, Conditional_Prob_Distrib.png, "
          "Mean_Diff_Users_NonUsers.png")
    
    for variable in categorical_variables:
        print(f"Conditional_Prob_Distrib_{variable}.png")

    for variable in continuous_variables:
        print(f"{variable}_Distrib_Cannabis_Class.png")
    
    
    
    

