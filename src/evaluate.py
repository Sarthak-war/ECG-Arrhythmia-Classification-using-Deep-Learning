"""
Held-out patient evaluation module for the trained 1D CNN ECG classifier.

Computes overall accuracy, macro/weighted & per-class precision, recall, F1-score,
confusion matrices (counts & row-normalized), and saves reports & figures to ``results/``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tensorflow import keras

from data_loader import AAMI_CLASSES, AAMI_CLASS_DESCRIPTIONS, DEFAULT_PROCESSED_DIR, PROJECT_ROOT
from train import DEFAULT_GRAPHS_DIR, DEFAULT_MODELS_DIR, load_processed_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("evaluate")

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


def plot_confusion_matrices(
    cm: np.ndarray,
    output_path: Path,
) -> Path:
    """Save side-by-side raw count and normalized percentage confusion matrices."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), np.maximum(row_sums, 1)) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=AAMI_CLASSES,
        yticklabels=AAMI_CLASSES,
        ax=ax1,
        cbar_kws={"label": "Beat Count"},
    )
    ax1.set_title("Confusion Matrix (Raw Beat Counts)", fontweight="bold")
    ax1.set_xlabel("Predicted Class")
    ax1.set_ylabel("True Class")

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        xticklabels=AAMI_CLASSES,
        yticklabels=AAMI_CLASSES,
        vmin=0.0,
        vmax=100.0,
        ax=ax2,
        cbar_kws={"label": "Row Recall (%)"},
    )
    ax2.set_title("Confusion Matrix (Row-Normalized %)", fontweight="bold")
    ax2.set_xlabel("Predicted Class")
    ax2.set_ylabel("True Class")

    plt.suptitle("1D CNN Held-Out Patient Test Evaluation", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_per_class_metrics(
    per_class: Dict[str, Dict[str, float]],
    output_path: Path,
) -> Path:
    """Save grouped bar chart of per-class precision, recall, and F1-score."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    prec = [per_class[c]["precision"] * 100.0 for c in AAMI_CLASSES]
    rec = [per_class[c]["recall"] * 100.0 for c in AAMI_CLASSES]
    f1 = [per_class[c]["f1_score"] * 100.0 for c in AAMI_CLASSES]

    x = np.arange(len(AAMI_CLASSES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.2))
    b1 = ax.bar(x - width, prec, width, label="Precision", color="#1f77b4")
    b2 = ax.bar(x, rec, width, label="Recall", color="#2ca02c")
    b3 = ax.bar(x + width, f1, width, label="F1-Score", color="#ff7f0e")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n({AAMI_CLASS_DESCRIPTIONS[c]})" for c in AAMI_CLASSES], fontsize=9)
    ax.set_ylim(0, 120)
    ax.set_ylabel("Score (%)")
    ax.set_title("Per-Class Performance on Held-Out Test Patients", fontweight="bold")
    ax.legend(loc="upper center", ncol=3, frameon=True)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def evaluate_model(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    graphs_dir: Path = DEFAULT_GRAPHS_DIR,
) -> Dict[str, object]:
    """Evaluate ``best_ecg_model.keras`` strictly on held-out test patients."""
    processed_dir = Path(processed_dir)
    models_dir = Path(models_dir)
    results_dir = Path(results_dir)
    graphs_dir = Path(graphs_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "best_ecg_model.keras"
    split_path = processed_dir / "patient_splits.json"
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run train.py first.")
    if not split_path.is_file():
        raise FileNotFoundError(f"Patient split file not found at {split_path}. Run train.py first.")

    with open(split_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    # Verify zero patient-level leakage
    train_set = set(splits["train"])
    val_set = set(splits["val"])
    test_set = set(splits["test"])
    if not (train_set.isdisjoint(test_set) and val_set.isdisjoint(test_set)):
        raise RuntimeError("Patient leakage detected between train/val and test sets!")

    X, y, record_ids = load_processed_dataset(processed_dir)
    test_mask = np.isin(record_ids, splits["test"])
    X_test = np.expand_dims(X[test_mask], axis=-1)
    y_test = y[test_mask]

    logger.info("Evaluating on %d held-out beats across %d test patients: %s", len(y_test), len(splits["test"]), splits["test"])

    model = keras.models.load_model(model_path)
    y_prob = model.predict(X_test, batch_size=256, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    labels_idx = list(range(len(AAMI_CLASSES)))
    acc = float(accuracy_score(y_test, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=labels_idx, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=labels_idx, average="weighted", zero_division=0
    )
    prec_cls, rec_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_test, y_pred, labels=labels_idx, average=None, zero_division=0
    )

    cm = confusion_matrix(y_test, y_pred, labels=labels_idx)
    report_str = classification_report(
        y_test,
        y_pred,
        labels=labels_idx,
        target_names=[f"{c} ({AAMI_CLASS_DESCRIPTIONS[c]})" for c in AAMI_CLASSES],
        digits=4,
        zero_division=0,
    )

    per_class = {}
    for i, cls in enumerate(AAMI_CLASSES):
        per_class[cls] = {
            "description": AAMI_CLASS_DESCRIPTIONS[cls],
            "precision": round(float(prec_cls[i]), 4),
            "recall": round(float(rec_cls[i]), 4),
            "f1_score": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
        }

    metrics = {
        "test_records": splits["test"],
        "n_test_records": len(splits["test"]),
        "n_test_beats": int(len(y_test)),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(prec_macro), 4),
        "macro_recall": round(float(rec_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(prec_weighted), 4),
        "weighted_recall": round(float(rec_weighted), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }

    cm_path = results_dir / "confusion_matrix.png"
    plot_confusion_matrices(cm, cm_path)
    plot_per_class_metrics(per_class, graphs_dir / "08_per_class_performance.png")

    report_path = results_dir / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("MIT-BIH ECG Arrhythmia 1D CNN — Held-Out Patient Evaluation Report\n")
        f.write("=" * 72 + "\n")
        f.write(f"Test Patients ({len(splits['test'])}): {', '.join(splits['test'])}\n")
        f.write(f"Total Test Heartbeats: {len(y_test):,}\n")
        f.write(f"Overall Accuracy:      {acc:.4f}\n")
        f.write(f"Macro Precision:       {prec_macro:.4f}\n")
        f.write(f"Macro Recall:          {rec_macro:.4f}\n")
        f.write(f"Macro F1-Score:        {f1_macro:.4f}\n")
        f.write(f"Weighted F1-Score:     {f1_weighted:.4f}\n\n")
        f.write(report_str)
        f.write("\nConfusion Matrix (rows=True, cols=Predicted [N, S, V, F, Q]):\n")
        f.write(np.array2string(cm, separator=", ") + "\n")

    with open(results_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Accuracy=%.4f | Macro F1=%.4f | Weighted F1=%.4f", acc, f1_macro, f1_weighted)
    logger.info("Saved classification report to %s and confusion matrix to %s", report_path, cm_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained 1D CNN on held-out patients.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--graphs-dir", type=Path, default=DEFAULT_GRAPHS_DIR)
    args = parser.parse_args()

    metrics = evaluate_model(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        graphs_dir=args.graphs_dir,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
