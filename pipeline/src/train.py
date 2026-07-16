import argparse, os, mlflow, pandas as pd
from sklearn.ensemble import RandomForestClassifier

parser = argparse.ArgumentParser()
parser.add_argument("--train_data", type=str)
parser.add_argument("--model_output", type=str)
parser.add_argument("--n_estimators", type=int, default=300)
parser.add_argument("--max_depth", type=int, default=10)
args = parser.parse_args()

mlflow.sklearn.autolog()
df = pd.read_csv(f"{args.train_data}/train.csv")
X, y = df.drop(columns=["Class"]), df["Class"]

with mlflow.start_run():
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        class_weight="balanced_subsample",
        random_state=42,
    )
    model.fit(X, y)
    mlflow.sklearn.save_model(model, args.model_output)
