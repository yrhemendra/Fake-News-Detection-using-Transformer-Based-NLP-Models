"""
evaluate.py

Shared evaluation utilities: metric computation, confusion matrix plotting,
and saving a text report. Used by both train_ml_models.py and train_bert.py.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")  # safe for headless/server environments
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
    }


def plot_confusion_matrix(y_true, y_pred, model_name: str, results_dir: str = RESULTS_DIR):
    os.makedirs(results_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fake", "Real"],
        yticklabels=["Fake", "Real"],
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()

    save_path = os.path.join(results_dir, f"confusion_matrix_{model_name.replace(' ', '_').lower()}.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    return save_path


def save_report(y_true, y_pred, model_name: str, results_dir: str = RESULTS_DIR):
    os.makedirs(results_dir, exist_ok=True)
    metrics = compute_metrics(y_true, y_pred)
    report_text = classification_report(y_true, y_pred, target_names=["Fake", "Real"])

    json_path = os.path.join(results_dir, f"metrics_{model_name.replace(' ', '_').lower()}.json")
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)

    txt_path = os.path.join(results_dir, f"report_{model_name.replace(' ', '_').lower()}.txt")
    with open(txt_path, "w") as f:
        f.write(f"Classification Report - {model_name}\n")
        f.write("=" * 50 + "\n")
        f.write(report_text)

    return metrics


def full_evaluation(y_true, y_pred, model_name: str, results_dir: str = RESULTS_DIR):
    """Compute metrics, save JSON/TXT report, and save confusion matrix plot."""
    metrics = save_report(y_true, y_pred, model_name, results_dir)
    cm_path = plot_confusion_matrix(y_true, y_pred, model_name, results_dir)

    print(f"\n[{model_name}] Results")
    print("-" * 40)
    for k, v in metrics.items():
        print(f"{k:>10}: {v:.4f}")
    print(f"Confusion matrix saved to: {cm_path}")

    return metrics
