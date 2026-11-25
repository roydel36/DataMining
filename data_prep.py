import pandas as pd
import numpy as np
import matplotlib as pyplot

#Cleans up and prepares the data. First, all the instances that have said they have used Semer are removed since it is a fake drug and can
#manipulate our training results. Then, we drop the ID columns and 18/19 target columns to only keep the 12 attributes and the "Cannabis" classifications.
#Cannabis is then binarized from 7 class labels into 2, either a user or non-user. The last part of this function is converting the attributes matrix and target vector
#into NumPy arrays.
def dataset_setup(data):
    data = data[data["Semer"] == "CL0"]

    X_matrix = data.drop(columns=["ID", "Alcohol", "Amphet", "Amyl", "Benzos", "Caff", "Cannabis", "Choc", "Coke", "Crack", "Ecstasy", "Heroin", "Ketamine", "Legalh", "LSD", "Meth", "Mushrooms", "Nicotine", "Semer", "VSA"])
    X_matrix = X_matrix.to_numpy()

    class_labels = {"CL0": 0, "CL1": 0, "CL2": 0, "CL3": 1, "CL4": 1, "CL5": 1, "CL6": 1}

    y_vector = data["Cannabis"].map(class_labels)
    y_vector = y_vector.to_numpy()

    return X_matrix, y_vector


#Splits the data into 5 folds for 5-fold cross-validation. First, the random seed is set to 0 so all three of us get the exact same folds every time.
#Then, the rows of the non-users and the users are found and shuffled separately, since the original file is sorted and would give unbalanced folds.
#Each group is then cut into 5 nearly equal pieces. The last part of this function builds each fold from one piece of non-users and one piece of users,
#so every fold has the same mix of users and non-users (stratified). It returns a list of 5 arrays holding the row numbers in each fold.
def make_folds(y_vector):
    np.random.seed(0)

    nonuser_rows = np.random.permutation(np.where(y_vector == 0)[0])
    user_rows = np.random.permutation(np.where(y_vector == 1)[0])

    nonuser_pieces = np.array_split(nonuser_rows, 5)
    user_pieces = np.array_split(user_rows, 5)

    folds = []
    for k in range(5):
        folds.append(np.concatenate([nonuser_pieces[k], user_pieces[k]]))

    return folds


#Splits the data into a training set and a test set for one round of cross-validation. First, the fold number k (0 to 4) picks which fold is the test set.
#Then, the rows in that fold are pulled out of the X matrix and y vector to make X_test and y_test. The last part of this function deletes those test rows
#to make X_train and y_train from the other 4 folds, so no person is ever in both sets. Running this for k = 0 to 4 tests every person exactly once.
def get_fold(X_matrix, y_vector, folds, k):

    test_rows = folds[k]
    X_test = X_matrix[test_rows]
    y_test = y_vector[test_rows]

    X_train = np.delete(X_matrix, test_rows, axis=0)
    y_train = np.delete(y_vector, test_rows)

    return X_train, y_train, X_test, y_test