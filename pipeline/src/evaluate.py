import argparse, json, mlflow.sklearn, pandas as pd
from sklearn.metrics import average_precision_score

parser = argparse.ArgumentParser()
parser.add_argument("--model_input", type=str)
parser.add_argument("--test_data", type=str)
parser.add_argument("--metrics_output", type=str)
parser.add_argument("--min_avg_precision", type=float, default=0.75)
args = parser.parse_args()

model = mlflow.sklearn.load_model(args.model_input)
df = pd.read_csv(f"{args.test_data}/test.csv")
X, y = df.drop(columns=["Class"]), df["Class"]
probs = model.predict_proba(X)[:, 1]
ap = average_precision_score(y, probs)

result = {"avg_precision": float(ap), "should_register": bool(ap >= args.min_avg_precision)}
with open(f"{args.metrics_output}/metrics.json", "w") as f:
    json.dump(result, f)

print(f"avg_precision={ap:.4f}  should_register={result['should_register']}")
