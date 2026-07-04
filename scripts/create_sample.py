import pandas as pd

df = pd.read_json(
    "../data/raw/gsm8k_test.jsonl",
    lines=True
)

sample_df = df.head(100)

sample_df.to_csv(
    "../data/processed/gsm8k_100.csv",
    index=False
)

print("Created 100 question sample")