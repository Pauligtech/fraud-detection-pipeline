"""
Real-time transaction stream simulator.

Samples rows from creditcard.csv (holding out the ground-truth "Class"
label) and posts them to a live Azure ML online endpoint at a configurable
rate, printing the model's fraud decision for each one as it streams back.

Usage:
    python stream.py \
        --data data/creditcard.csv \
        --endpoint_url https://fraud-endpoint-dev.<region>.inference.ml.azure.com/score \
        --api_key <primary key from `az ml online-endpoint get-credentials`> \
        --rate 2 \
        --batch_size 1
"""
import argparse
import json
import time
import pandas as pd
import requests


def load_transactions(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df  # keep "Class" for our own accuracy tracking; score.py drops it


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/creditcard.csv")
    parser.add_argument("--endpoint_url", type=str, required=True)
    parser.add_argument("--api_key", type=str, required=True)
    parser.add_argument("--rate", type=float, default=1.0, help="requests per second")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="0 = stream forever")
    args = parser.parse_args()

    df = load_transactions(args.data)
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {args.api_key}",
    }

    sent = 0
    correct = 0
    print(f"Streaming from {args.data} -> {args.endpoint_url}  (rate={args.rate}/s)\n")

    try:
        while True:
            batch = df.sample(args.batch_size)
            true_labels = batch["Class"].tolist()
            payload = {"data": batch.drop(columns=["Class"]).to_dict(orient="records")}

            start = time.time()
            resp = requests.post(args.endpoint_url, headers=headers, data=json.dumps(payload), timeout=10)
            latency_ms = (time.time() - start) * 1000

            try:
                result = resp.json()
                preds = result.get("predictions", [])
            except Exception:
                preds = []
                print(f"  [!] bad response ({resp.status_code}): {resp.text[:200]}")

            for (_, row), true_label, pred in zip(batch.iterrows(), true_labels, preds):
                decision = pred.get("decision", "?")
                prob = pred.get("fraud_probability", float("nan"))
                predicted_fraud = decision in ("block", "flag_for_review")
                if predicted_fraud == bool(true_label):
                    correct += 1
                flag = "🚨" if predicted_fraud else "  "
                print(
                    f"{flag} amount=${row['Amount']:>8.2f}  "
                    f"fraud_prob={prob:.4f}  decision={decision:<15s}  "
                    f"(true_label={'fraud' if true_label else 'legit'})  "
                    f"[{latency_ms:.0f}ms]"
                )

            sent += args.batch_size
            if args.limit and sent >= args.limit:
                break
            time.sleep(1.0 / args.rate)

    except KeyboardInterrupt:
        pass
    finally:
        if sent:
            print(f"\nSent {sent} transactions. Running accuracy vs. ground truth: {correct/sent:.2%}")


if __name__ == "__main__":
    main()
