import argparse
import matplotlib
matplotlib.use("Agg")

import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def main(data_path, n_estimators, max_depth):
    df = pd.read_csv(data_path)
    X = df.drop(columns=["Diabetes_binary"])
    y = df["Diabetes_binary"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.autolog()

    with mlflow.start_run():
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"Accuracy: {acc:.4f}")

        # log model eksplisit di artifact path "model" -> dipakai build Docker
        mlflow.sklearn.log_model(model, "model", input_example=X_train.iloc[:5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="cleaned_diabetes_data.csv")
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=int, default=20)
    args = parser.parse_args()
    main(args.data_path, args.n_estimators, args.max_depth)