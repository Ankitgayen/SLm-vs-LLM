import pandas as pd

results = []

results.append({
    "question_id": 1,
    "prediction": "18",
    "actual": "18",
    "correct": True
})

results.append({
    "question_id": 2,
    "prediction": "25",
    "actual": "30",
    "correct": False
})

df = pd.DataFrame(results)

accuracy = df["correct"].mean() * 100

print(f"Accuracy: {accuracy:.2f}%")

df.to_csv(
    "../results/baseline/results.csv",
    index=False
)

print("Results saved!")