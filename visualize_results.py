"""
visualize_results.py

Visualize training and evaluation results
for Anomaly Transformer experiments.
"""

import pandas as pd
import matplotlib.pyplot as plt


PASTEL_PURPLE = "#b8a1d9"
PASTEL_PINK = "#f2b5d4"
PASTEL_GREEN = "#b7d7c8"
PASTEL_ORANGE = "#f4c095"

# ---------------------------------------------------
# Load experiment logs
# ---------------------------------------------------

train_log = pd.read_csv("logs/train_log.csv")
eval_log = pd.read_csv("logs/eval_results.csv")

# ---------------------------------------------------
# Experiment names
# ---------------------------------------------------

eval_log["display_name"] = [
    "Reference",
    "Tight Threshold",
    "Loose Threshold",
    "Reduced Capacity",
    "Weakened Association",
    "Increased LR",
    "Raw Evaluation"
]

# ---------------------------------------------------
# Manual runtime tracking (seconds)
# ---------------------------------------------------

eval_log["runtime_sec"] = [
    7244,
    7244,
    7244,
    6885,
    8135,
    6831,
    7244
]

# ---------------------------------------------------
# Keep only the first experiment for clean loss curve
# ---------------------------------------------------

first_run = train_log["run_name"].iloc[0]

train_curve_df = train_log[
    train_log["run_name"] == first_run
]

# ---------------------------------------------------
# Training vs Validation Loss Curve
# ---------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    train_curve_df["epoch"],
    train_curve_df["train_loss"],
    marker="o",
    linewidth=2,
    color=PASTEL_PURPLE,
    label="Train Loss"
)

plt.plot(
    train_curve_df["epoch"],
    train_curve_df["val_loss"],
    marker="o",
    linewidth=2,
    color=PASTEL_PINK,
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("Training vs Validation Loss")

plt.grid(alpha=0.3)

plt.legend()

plt.tight_layout()

plt.savefig(
    "training_curve.png",
    dpi=300
)

plt.close()

# ---------------------------------------------------
# Precision vs Recall Comparison
# ---------------------------------------------------

x = range(len(eval_log))

width = 0.35

plt.figure(figsize=(11, 5))

plt.bar(
    [i - width / 2 for i in x],
    eval_log["precision"],
    width=width,
    color=PASTEL_GREEN,
    label="Precision"
)

plt.bar(
    [i + width / 2 for i in x],
    eval_log["recall"],
    width=width,
    color=PASTEL_ORANGE,
    label="Recall"
)

plt.xticks(
    x,
    eval_log["display_name"],
    rotation=15,
    ha="right"
)

plt.ylabel("Score")

plt.title("Precision vs Recall Comparison")

plt.ylim(0, 1.05)

plt.grid(axis="y", alpha=0.3)

plt.legend()

plt.tight_layout()

plt.savefig(
    "precision_recall_comparison.png",
    dpi=300
)

plt.close()

# ---------------------------------------------------
# Runtime vs F1-score Tradeoff
# ---------------------------------------------------

plt.figure(figsize=(8, 5))

plt.scatter(
    eval_log["runtime_sec"],
    eval_log["f1"],
    s=180,
    color=PASTEL_PURPLE
)

for i in range(len(eval_log)):

    plt.text(
        eval_log["runtime_sec"].iloc[i] + 40,
        eval_log["f1"].iloc[i],
        eval_log["display_name"].iloc[i],
        fontsize=8
    )

plt.xlabel("Training Runtime (seconds)")

plt.ylabel("F1-score")

plt.title("Runtime vs Performance Tradeoff")

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "runtime_vs_f1.png",
    dpi=300
)

plt.close()


print("\nVisualization complete.")
print("Saved figures:")
print("- training_curve.png")
print("- precision_recall_comparison.png")
print("- runtime_vs_f1.png")