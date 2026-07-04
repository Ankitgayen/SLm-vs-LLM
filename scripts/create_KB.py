import pandas as pd

# Load GSM8K dataset
df = pd.read_json(
    "../data/raw/gsm8k_test.jsonl",
    lines=True
)

# First 100 solved examples
knowledge_base = df.head(100)

knowledge_base.to_csv(
    "../data/processed/rag_knowledge_base.csv",
    index=False
)

print(f"Knowledge Base Created: {len(knowledge_base)} questions")