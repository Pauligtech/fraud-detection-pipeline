import argparse, json
from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model
from azure.ai.ml.constants import AssetTypes
from azure.identity import DefaultAzureCredential

parser = argparse.ArgumentParser()
parser.add_argument("--model_input", type=str)
parser.add_argument("--metrics_input", type=str)
parser.add_argument("--subscription_id", type=str)
parser.add_argument("--resource_group", type=str)
parser.add_argument("--workspace", type=str)
parser.add_argument("--model_name", type=str, default="fraud-model")
args = parser.parse_args()

with open(f"{args.metrics_input}/metrics.json") as f:
    metrics = json.load(f)

if not metrics["should_register"]:
    print(f"avg_precision={metrics['avg_precision']:.4f} below threshold — skipping registration")
else:
    client = MLClient(
        DefaultAzureCredential(),
        subscription_id=args.subscription_id,
        resource_group_name=args.resource_group,
        workspace_name=args.workspace,
    )
    model = Model(
        path=args.model_input,
        name=args.model_name,
        type=AssetTypes.MLFLOW_MODEL,
        description=f"avg_precision={metrics['avg_precision']:.4f}",
    )
    registered = client.models.create_or_update(model)
    print(f"registered {registered.name} v{registered.version}")
