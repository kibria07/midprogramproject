import os

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def main():
    iris = load_iris()
    X = iris.data[:, [0]]
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression()
    model.fit(X_train, y_train)
    print(f"Test accuracy: {model.score(X_test, y_test):.1%}")

    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/model.joblib")


if __name__ == "__main__":
    main()