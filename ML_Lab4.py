import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

# -------------------------
# A1 FUNCTIONS
# -------------------------
def train_knn(X_train, y_train, k):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model


def classification_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    return cm, precision, recall, f1


# -------------------------
# A2 FUNCTION
# -------------------------
def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mse, rmse, mape, r2


# -------------------------
# A3 FUNCTION
# -------------------------
def generate_training_data():
    X = np.random.randint(1, 11, size=(20, 2))
    y = np.array([0 if x[0] + x[1] < 12 else 1 for x in X])
    return X, y


# -------------------------
# A4 FUNCTION
# -------------------------
def generate_test_data():
    values = np.arange(0, 10, 0.1)
    X, Y = np.meshgrid(values, values)
    return np.c_[X.ravel(), Y.ravel()]


# -------------------------
# A7 FUNCTION
# -------------------------
def tune_knn(X_train, y_train):
    param_grid = {'n_neighbors': list(range(1, 21))}
    grid = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5)
    grid.fit(X_train, y_train)
    return grid.best_params_, grid.best_score_


# =========================
# MAIN PROGRAM
# =========================
if __name__ == "__main__":

    # -------- A1 ----------
    X = np.random.rand(200, 5)
    y = np.random.randint(0, 2, 200)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = train_knn(X_train, y_train, k=3)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_results = classification_metrics(y_train, y_train_pred)
    test_results = classification_metrics(y_test, y_test_pred)

    print("A1 – TRAIN CONFUSION MATRIX:\n", train_results[0])
    print("Train Precision, Recall, F1:", train_results[1:])

    print("\nA1 – TEST CONFUSION MATRIX:\n", test_results[0])
    print("Test Precision, Recall, F1:", test_results[1:])

    # -------- A2 ----------
    y_actual = np.array([100, 150, 200, 250])
    y_predicted = np.array([110, 140, 210, 240])

    mse, rmse, mape, r2 = regression_metrics(y_actual, y_predicted)

    print("\nA2 – Regression Metrics")
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("MAPE:", mape)
    print("R2 Score:", r2)

    # -------- A3 ----------
    X_train2, y_train2 = generate_training_data()

    plt.scatter(X_train2[y_train2 == 0][:, 0], X_train2[y_train2 == 0][:, 1], color='blue')
    plt.scatter(X_train2[y_train2 == 1][:, 0], X_train2[y_train2 == 1][:, 1], color='red')
    plt.title("A3 – Training Data")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()

    # -------- A4 ----------
    X_test2 = generate_test_data()
    model = train_knn(X_train2, y_train2, k=3)
    y_test2 = model.predict(X_test2)

    plt.scatter(X_test2[y_test2 == 0][:, 0], X_test2[y_test2 == 0][:, 1], s=1, color='blue')
    plt.scatter(X_test2[y_test2 == 1][:, 0], X_test2[y_test2 == 1][:, 1], s=1, color='red')
    plt.title("A4 – kNN (k=3)")
    plt.show()

    # -------- A5 ----------
    for k in [1, 3, 5, 7]:
        model = train_knn(X_train2, y_train2, k)
        y_pred_k = model.predict(X_test2)

        plt.scatter(X_test2[y_pred_k == 0][:, 0], X_test2[y_pred_k == 0][:, 1], s=1)
        plt.scatter(X_test2[y_pred_k == 1][:, 0], X_test2[y_pred_k == 1][:, 1], s=1)
        plt.title(f"A5 – kNN with k = {k}")
        plt.show()

    # -------- A7 ----------
    best_k, best_score = tune_knn(X_train2, y_train2)

    print("\nA7 – Hyperparameter Tuning")
    print("Best k:", best_k)
    print("Best CV Score:", best_score)
