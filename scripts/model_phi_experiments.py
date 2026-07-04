import pandas as pd
import time
from model_phi import get_prediction
from utils import extract_ground_truth
from utils import extract_final_answer

# -----------------------------
# CONFIG
# -----------------------------
START = 41
END = 51

DATA_PATH = "../data/processed/gsm8k_100.csv"
RESULT_PATH = "../results/baseline/results_phi_40.csv"

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv(DATA_PATH)

# print(df)
# Select batch
df = df.iloc[START:END]

results = []

print(f"\nRunning Questions {START} to {END-1}")
print("-" * 50)

# -----------------------------
# EVALUATION LOOP
# -----------------------------
for idx, row in df.iterrows():

    question = row["question"]

    actual = extract_ground_truth(
        row["answer"]
    )

    try:

        start_time = time.time()

        prediction_text = get_prediction(
            question
        )

        latency = round(
            time.time() - start_time,
            2
        )

        prediction = extract_final_answer(
            prediction_text
        )

        correct = str(prediction) == str(actual)

        results.append({
            "question_id": idx,
            "prediction": prediction,
            "actual": actual,
            "correct": correct,
            "latency": latency,
            "raw_response": prediction_text
        })

        # Save after every question
        pd.DataFrame(results).to_csv(
            RESULT_PATH,
            index=False
        )

        print(
            f"{idx + 1}/{START + len(df)} | "
            f"Pred={prediction} | "
            f"Actual={actual} | "
            f"Correct={correct} | "
            f"Latency={latency}s"
        )

        # Gemini Free Tier Protection
        time.sleep(15)

    except Exception as e:

        print(
            f"Error on Question {idx}: {e}"
        )

        continue

# -----------------------------
# FINAL METRICS
# -----------------------------
results_df = pd.DataFrame(results)

accuracy = (
    results_df["correct"].mean()
) * 100

avg_latency = (
    results_df["latency"].mean()
)

print("\n" + "=" * 50)

print(
    f"Accuracy: {accuracy:.2f}%"
)

print(
    f"Average Latency: {avg_latency:.2f} sec"
)

print("=" * 50)

# Final Save
results_df.to_csv(
    RESULT_PATH,
    index=False
)

print(
    f"\nResults saved to: {RESULT_PATH}"
)