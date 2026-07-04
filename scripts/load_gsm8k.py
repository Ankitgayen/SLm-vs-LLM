import pandas as pd

url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"

df = pd.read_json(url, lines=True)

df.to_json(
    "../data/raw/gsm8k_test.jsonl",
    orient="records",
    lines=True
)

df.to_csv(
    "../data/raw/gsm8k_test.csv",
    index=False
)

print("Saved:", len(df))