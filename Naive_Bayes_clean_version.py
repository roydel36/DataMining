#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 07:45:39 2026

@author: chanelmalette
"""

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

#Identifying categorical and continuous variables
categorical_indices = [0, 1, 2, 3, 4]
continuous_indices = [5, 6, 7, 8, 9, 10, 11]


# =============================
# =============================
# MODEL USED BY THE ENSEMBLE
# =============================
# =============================

#Mixed Naive Bayes: CategoricalNB (with Laplace smoothing) for the 5 categorical
#attributes and GaussianNB for the 7 continuous attributes, combined using one
#shared class prior. fit() learns from the training data, predict() returns 0/1.
class MixedNaiveBayes:

    def fit(self, X_train, y_train):

        #Separate categorical and continuous predictors
        X_train_cat = X_train[:, categorical_indices]
        X_train_cont = X_train[:, continuous_indices]

        #Encode categorical variables (learned from the training data only)
        self.encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )

        X_train_cat = self.encoder.fit_transform(
            X_train_cat
        ).astype(int) + 1

        #Train the two Naive Bayes components using laplace smoothing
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

        #Verify that both models learned identical class priors
        cat_prior = np.exp(self.cat_model.class_log_prior_)
        gauss_prior = self.gauss_model.class_prior_

        assert np.allclose(cat_prior, gauss_prior)

        return self

    def predict(self, X):

        #Separate and encode the predictors the same way as in fit()
        X_cat = self.encoder.transform(
            X[:, categorical_indices]
        ).astype(int) + 1
        X_cont = X[:, continuous_indices]

        #Combine likelihoods using one shared class prior
        cat_log = self.cat_model.predict_log_proba(X_cat)
        gauss_log = self.gauss_model.predict_log_proba(X_cont)

        prior = self.cat_model.class_log_prior_

        mixed_log_scores = cat_log + gauss_log - prior

        return self.cat_model.classes_[
            np.argmax(mixed_log_scores, axis=1)
        ]


#Trains the mixed Naive Bayes model on one training set.
#The ensemble imports this function:
#    from Naive_Bayes_clean_version import train_naive_bayes
#    nb_model = train_naive_bayes(X_train, y_train)
#    nb_model.predict(X_train), nb_model.predict(X_test)   # 0/1 predictions
def train_naive_bayes(X_train, y_train):
    return MixedNaiveBayes().fit(X_train, y_train)


#Everything below runs only when this file is run directly
#(python Naive_Bayes_clean_version.py), not when the ensemble imports it.
if __name__ == "__main__":

    drug_data = pd.read_csv("drug_consumption.csv")
    print(drug_data.head())

    X_matrix, y_vector = dataset_setup(drug_data)

    print(X_matrix[:5])
    print(y_vector[:5])

    print("Processed X dimensions:", X_matrix.shape)  # Processed X dimensions: (1877, 12)
    print("Processed y dimensions:", y_vector.shape)  # Processed y dimensions: (1877,)

    print("Number of non-users:", np.sum(y_vector == 0))  # Number of non-users: 886
    print("Number of users:", np.sum(y_vector == 1))      # Number of users: 991
    print("Total observations:", len(y_vector))           # Total observations: 1877


    predictor_data = drug_data[
        drug_data["Semer"] == "CL0"
    ].drop(columns=[
        "ID", "Alcohol", "Amphet", "Amyl", "Benzos",
        "Caff", "Cannabis", "Choc", "Coke", "Crack",
        "Ecstasy", "Heroin", "Ketamine", "Legalh",
        "LSD", "Meth", "Mushrooms", "Nicotine",
        "Semer", "VSA"
    ])

    #Verify that predictor_data and X_matrix contain the same observations
    print("Predictor data dimensions:", predictor_data.shape)
    print("X_matrix dimensions:", X_matrix.shape)
    # Predictor data dimensions: (1877, 12)
    # X_matrix dimensions: (1877, 12)



    # =============================
    # =============================
    # CROSS-VALIDATION (K = 5)
    # =============================
    # =============================

    #Setting up the 5-fold cross validation
    folds = make_folds(y_vector)

    results = []

    for k in range(5):

        print(f"\n========== FOLD {k + 1} ==========")

        #Split training and testing data
        X_train, y_train, X_test, y_test = get_fold(
            X_matrix, y_vector, folds, k
        )

        #Train the mixed Naive Bayes model (same function the ensemble uses)
        nb_model = train_naive_bayes(X_train, y_train)

        #Display the class priors learned by both components
        print("Categorical priors:", np.exp(nb_model.cat_model.class_log_prior_))
        print("Gaussian priors:", nb_model.gauss_model.class_prior_)

        #Predict training and testing observations
        y_train_pred = nb_model.predict(X_train)
        y_test_pred = nb_model.predict(X_test)

        #Calculate training and testing accuracy
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)

        #Calculate confusion matrix
        tn, fp, fn, tp = confusion_matrix(
            y_test, y_test_pred, labels=[0, 1]
        ).ravel()

        #Calculate performance metrics
        precision = precision_score(y_test, y_test_pred, zero_division=0)
        recall = recall_score(y_test, y_test_pred, zero_division=0)
        f1 = f1_score(y_test, y_test_pred, zero_division=0)

        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

        #Store results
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

        #Display fold results
        print("Training accuracy:", round(train_accuracy, 4))
        print("Testing accuracy:", round(test_accuracy, 4))
        print("Confusion matrix:")
        print(np.array([[tn, fp], [fn, tp]]))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1-score:", round(f1, 4))
        print("False positive rate:", round(fpr, 4))
        print("False negative rate:", round(fnr, 4))

    #Summarize all five folds
    results_df = pd.DataFrame(results)

    print("\n========== CROSS-VALIDATION RESULTS ==========")
    print(results_df)

    print("\nAVERAGE PERFORMANCE:")
    print(results_df.drop(columns="Fold").mean())


    # ========== FOLD 1 ==========
    # Training accuracy: 0.8167
    # Testing accuracy: 0.7666
    # Confusion matrix:
    # [[146  32]
    #  [ 56 143]]
    # Precision: 0.8171
    # Recall: 0.7186
    # F1-score: 0.7647
    # False positive rate: 0.1798
    # False negative rate: 0.2814


    # ========== FOLD 2 ==========
    # Training accuracy: 0.8149
    # Testing accuracy: 0.784
    # Confusion matrix:
    # [[142  35]
    #  [ 46 152]]
    # Precision: 0.8128
    # Recall: 0.7677
    # F1-score: 0.7896
    # False positive rate: 0.1977
    # False negative rate: 0.2323


    # ========== FOLD 3 ==========
    # Training accuracy: 0.8096
    # Testing accuracy: 0.824
    # Confusion matrix:
    # [[148  29]
    #  [ 37 161]]
    # Precision: 0.8474
    # Recall: 0.8131
    # F1-score: 0.8299
    # False positive rate: 0.1638
    # False negative rate: 0.1869


    # ========== FOLD 4 ==========
    # Training accuracy: 0.8029
    # Testing accuracy: 0.8293
    # Confusion matrix:
    # [[148  29]
    #  [ 35 163]]
    # Precision: 0.849
    # Recall: 0.8232
    # F1-score: 0.8359
    # False positive rate: 0.1638
    # False negative rate: 0.1768


    # ========== FOLD 5 ==========
    # Training accuracy: 0.8069
    # Testing accuracy: 0.8213
    # Confusion matrix:
    # [[146  31]
    #  [ 36 162]]
    # Precision: 0.8394
    # Recall: 0.8182
    # F1-score: 0.8286
    # False positive rate: 0.1751
    # False negative rate: 0.1818


    # ========== CROSS-VALIDATION RESULTS ==========
    #    Fold  Training Accuracy  Testing Accuracy  Precision  ...   TN  FP  FN   TP
    # 0     1           0.816667          0.766578   0.817143  ...  146  32  56  143
    # 1     2           0.814913          0.784000   0.812834  ...  142  35  46  152
    # 2     3           0.809587          0.824000   0.847368  ...  148  29  37  161
    # 3     4           0.802929          0.829333   0.848958  ...  148  29  35  163
    # 4     5           0.806924          0.821333   0.839378  ...  146  31  36  162


    # [5 rows x 13 columns]

    # AVERAGE PERFORMANCE:
    # Training Accuracy        0.810204
    # Testing Accuracy         0.805049
    # Precision                0.833136
    # Recall                   0.788163
    # F1-Score                 0.809751
    # Balanced Accuracy        0.806047
    # False Positive Rate      0.176068
    # False Negative Rate      0.211837
    # TN                     146.000000
    # FP                      31.200000
    # FN                      42.000000
    # TP                     156.200000

    # =======================================
    # VISUALISING CROSS-VALIDATION RESULTS
    # =======================================


    # TRAINING VS TESTING ACCURACY

    #bar graphs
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
    plt.show()


    #line graphs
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
    plt.show()


    # CLASSIFICATION PERFORMANCE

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
    plt.show()



    # OVERALL CONFUSION MATRIX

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
    plt.show()



    # ===================================================
    # ===================================================
    # CALCULATING CATEGORICAL CONDITIONAL PROBABILITIES
    # ===================================================
    # ===================================================

    #Defining category labels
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

    #Dictionary of category variables
    categorical_variables = [
        "Age",
        "Gender",
        "Education",
        "Country",
        "Ethnicity"
    ]

    #Combine predictors and Cannabis target
    categorical_data = predictor_data[categorical_variables].copy()
    categorical_data["Cannabis"] = y_vector

    #Laplace smoothing parameter
    alpha = 1.0

    #Generate conditional probability tables
    for variable in categorical_variables:

        print(f"\n========== {variable} ==========")

        # Count occurrences of each category by Cannabis class
        counts = pd.crosstab(
            categorical_data[variable],
            categorical_data["Cannabis"]
        )

        # Ensure both classes are represented
        counts = counts.reindex(columns=[0, 1], fill_value=0)

        # Number of possible categories
        q = categorical_data[variable].nunique()

        # Total observations in each Cannabis class
        class_totals = categorical_data["Cannabis"].value_counts()

        # Calculate Laplace-smoothed conditional probabilities
        probabilities = (
            counts + alpha
        ).div(
            class_totals + alpha * q,
            axis=1
        )

        # Combine counts and probabilities
        table = pd.DataFrame({
            "Non-users (Count)": counts[0],
            "Users (Count)": counts[1],
            "P(Value | Non-user)": probabilities[0],
            "P(Value | User)": probabilities[1]
        })

        # Replace numerical category codes with descriptive labels
        table = table.rename(
            index=category_labels[variable]
        )

        print(table.round(4).to_string())

        # ========== Age ==========
        #        Non-users (Count)  Users (Count)  P(Value | Non-user)  P(Value | User)
        # Age                                                                          
        # 18-24                107            530               0.1211           0.5326
        # 25-34                243            237               0.2735           0.2387
        # 35-44                233            122               0.2623           0.1234
        # 45-54                219             75               0.2466           0.0762
        # 55-64                 67             26               0.0762           0.0271
        # 65+                   17              1               0.0202           0.0020

        # ========== Gender ==========
        #         Non-users (Count)  Users (Count)  P(Value | Non-user)  P(Value | User)
        # Gender                                                                        
        # Male                  308            632                0.348           0.6375
        # Female                578            359                0.652           0.3625

        # ========== Education ==========
        #                                     Non-users (Count)  Users (Count)  P(Value | Non-user)  P(Value | User)
        # Education                                                                                                 
        # Left school before 16 years                        10             18               0.0123            0.019
        # Left school at 16 years                            55             43               0.0626            0.044
        # Left school at 17 years                            10             19               0.0123            0.020
        # Left school at 18 years                            31             68               0.0358            0.069
        # Some college/university, no degree                 98            405               0.1106            0.406
        # Professional certificate/diploma                  152            118               0.1709            0.119
        # University degree                                 276            202               0.3095            0.203
        # Masters degree                                    196             87               0.2201            0.088
        # Doctorate degree                                   58             31               0.0659            0.032

        # ========== Country ==========
        #                      Non-users (Count)  Users (Count)  P(Value | Non-user)  P(Value | User)
        # Country                                                                                    
        # USA                                 69            482               0.0784           0.4840
        # New Zealand                          1              4               0.0022           0.0050
        # Other                               31             87               0.0358           0.0882
        # Australia                           11             41               0.0134           0.0421
        # Republic of Ireland                  5             15               0.0067           0.0160
        # Canada                              32             55               0.0370           0.0561
        # UK                                 737            307               0.8264           0.3086

        # ========== Ethnicity ==========
        #                    Non-users (Count)  Users (Count)  P(Value | Non-user)  P(Value | User)
        # Ethnicity                                                                                
        # Black                             25              8               0.0291           0.0090
        # Asian                             22              3               0.0258           0.0040
        # White                            803            912               0.9003           0.9148
        # Mixed-White/Black                 11              8               0.0134           0.0090
        # Other                             17             45               0.0202           0.0461
        # Mixed-White/Asian                  8             12               0.0101           0.0130
        # Mixed-Black/Asian                  0              3               0.0011           0.0040



    # VISUALIZING CATEGORICAL PREDICTORS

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

        # Replace numerical codes with descriptive labels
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
        plt.show()



    # ==============================================
    # ==============================================
    # CALCULATING GAUSSIAN DISTRIBUTION PARAMETERS
    # ==============================================
    # ==============================================

    continuous_variables = [
        "Nscore",
        "Escore",
        "Oscore",
        "Ascore",
        "Cscore",
        "Impulsive",
        "SS"
    ]

    #Combine continuous predictors and Cannabis target
    continuous_data = predictor_data[continuous_variables].copy()
    continuous_data["Cannabis"] = y_vector

    #Comparing gaussian parameters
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

    # ========== GAUSSIAN COMPARISON ==========
    #  Variable  Non-user Mean  User Mean  Non-user SD  User SD  Mean Difference (User - Non-user)
    #    Nscore        -0.1153     0.1020       0.9451   1.0335                             0.2173
    #    Escore         0.0234    -0.0246       0.9245   1.0583                            -0.0481
    #    Oscore        -0.4117     0.3620       0.9169   0.9189                             0.7736
    #    Ascore         0.1364    -0.1232       0.9647   1.0092                            -0.2595
    #    Cscore         0.2957    -0.2651       0.9352   0.9776                            -0.5609
    # Impulsive        -0.2900     0.2693       0.9084   0.9164                             0.5593
    #        SS        -0.4585     0.3959       0.8875   0.8395                             0.8545



    # VISUALIZING CONTINUOUS PREDICTORS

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

            #Plot empirical distribution
            plt.hist(
                values,
                bins=25,
                density=True,
                alpha=0.25,
                color=color,
                label=f"{label} (Histogram)"
            )

            #Calculate Gaussian parameters
            mean = values.mean()
            std = values.std(ddof=1)

            #Plot fitted Gaussian distribution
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
        plt.show()


    #VISUALIZING CONTINUOUS PREDICTOR MEANS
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
    plt.show()

