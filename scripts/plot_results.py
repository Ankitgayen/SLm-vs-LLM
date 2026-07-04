import pandas as pd
import matplotlib.pyplot as plt

summary = pd.read_csv("../results_new/summary_llama.csv")

plt.figure(figsize=(8,5))

plt.bar(
    summary["Method"],
    summary["Accuracy (%)"]
)

plt.title("Accuracy Comparison")
plt.xlabel("Method")
plt.ylabel("Accuracy (%)")

plt.ylim(0,100)

for i, value in enumerate(summary["Accuracy (%)"]):
    plt.text(i, value + 1, f"{value:.2f}%", ha="center")

plt.tight_layout()

plt.savefig(
    "../results_new/accuracy_comparison_llama.png",
    dpi=300
)

plt.show()

plt.figure(figsize=(8,5))

plt.bar(
    summary["Method"],
    summary["Avg Latency (sec)"]
)

plt.title("Average Latency Comparison")
plt.xlabel("Method")
plt.ylabel("Latency (seconds)")

for i, value in enumerate(summary["Avg Latency (sec)"]):
    plt.text(i, value + 0.2, f"{value:.2f}", ha="center")

plt.tight_layout()

plt.savefig(
    "../results_new/latency_comparison_llama.png",
    dpi=300
)

plt.show()

plt.figure(figsize=(8,5))

x = range(len(summary))

plt.bar(
    x,
    summary["Correct"],
    label="Correct"
)

plt.bar(
    x,
    summary["Incorrect"],
    bottom=summary["Correct"],
    label="Incorrect"
)

plt.xticks(
    x,
    summary["Method"]
)

plt.ylabel("Number of Questions")

plt.title("Correct vs Incorrect Predictions")

plt.legend()

plt.tight_layout()

plt.savefig(
    "../results_new/correct_vs_incorrect_llama.png",
    dpi=300
)

plt.show()