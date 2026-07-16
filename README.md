# Fraud Detection — Run-through

Run these from your dev instance terminal (`~/cloudfiles/code/Users/paul.idowu01`),
after replacing the placeholder folder with these corrected files.
You'll need the Azure ML CLI v2 extension: `az extension add -n ml`.

## 0. One-time setup

```bash
# register the environment used by both the training pipeline and the endpoint
az ml environment create --file pipeline/environment/conda.yml \
    --name fraud-pipeline-env --resource-group <rg> --workspace-name <ws>

# register the raw dataset if not already an asset
az ml data create --name fraud-data --version 1 --type uri_file \
    --path data/creditcard.csv --resource-group <rg> --workspace-name <ws>
```

Your training-pipeline compute cluster needs a **system-assigned managed
identity** with the **AzureML Data Scientist** role on the workspace —
`register.py` uses `DefaultAzureCredential()`, which resolves to that
identity when running on compute. Set this in the Azure portal under the
compute cluster's Identity blade, or:

```bash
az ml compute update --name <your-cluster> --identity-type SystemAssigned \
    --resource-group <rg> --workspace-name <ws>
```

## 1. Run the training pipeline

```bash
cd pipeline
az ml job create --file pipeline.yml \
    --set inputs.subscription_id=<sub-id> \
    --set inputs.resource_group=<rg> \
    --set inputs.workspace=<ws> \
    --resource-group <rg> --workspace-name <ws> --stream
```

`--stream` tails logs live so you can watch prep -> train -> evaluate ->
register happen. If `avg_precision` clears 0.75, you'll see the model
registered as `fraud-model`.

## 2. Deploy dev/test (managed online endpoint — the modern ACI equivalent)

```bash
cd ../deploy
az ml online-endpoint create --file endpoint-dev.yml \
    --resource-group <rg> --workspace-name <ws>
az ml online-deployment create --file deployment-dev.yml --all-traffic \
    --resource-group <rg> --workspace-name <ws>

# get the scoring URL + key
az ml online-endpoint show --name fraud-endpoint-dev \
    --resource-group <rg> --workspace-name <ws> --query scoring_uri
az ml online-endpoint get-credentials --name fraud-endpoint-dev \
    --resource-group <rg> --workspace-name <ws> --query primaryKey
```

## 3. Stream live traffic at it

```bash
cd ..
python stream.py \
    --data data/creditcard.csv \
    --endpoint_url <scoring_uri from above> \
    --api_key <primaryKey from above> \
    --rate 2 --batch_size 1
```

You should see live approve / flag_for_review / block decisions printing
as fast as `--rate` allows, with a running accuracy readout on Ctrl+C.

## 4. Promote to AKS for production

Attach your AKS cluster to the workspace first (one-time, portal or
`az ml compute attach --type Kubernetes ...`), then edit
`deploy/endpoint-aks.yml` to point at that attached compute name, and:

```bash
cd deploy
az ml online-endpoint create --file endpoint-aks.yml \
    --resource-group <rg> --workspace-name <ws>
az ml online-deployment create --file deployment-aks.yml --all-traffic \
    --resource-group <rg> --workspace-name <ws>
```

Then re-point `stream.py --endpoint_url` at the AKS endpoint's scoring URI
the same way.

## Notes / things worth knowing

- Because the model is registered as an MLflow model, Azure *can* do
  no-code deployment without `score.py` at all — but you'd lose the
  approve/flag/block business logic, so the custom `score.py` here is
  worth keeping.
- `package.yml` (`az ml model package -f deploy/package.yml`) is optional —
  it pre-bakes model + environment + score.py into a single image, useful
  if you want faster deployment cold-starts or want to push the image to
  your own ACR instead of letting the endpoint build it on the fly.
