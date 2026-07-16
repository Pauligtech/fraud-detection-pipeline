import argparse, pandas as pd
from sklearn.model_selection import train_test_split

parser = argparse.ArgumentParser()
parser.add_argument("--raw_data", type=str)
parser.add_argument("--train_data", type=str)
parser.add_argument("--test_data", type=str)
args = parser.parse_args()

df = pd.read_csv(args.raw_data)
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["Class"], random_state=42)

train_df.to_csv(f"{args.train_data}/train.csv", index=False)
test_df.to_csv(f"{args.test_data}/test.csv", index=False)
