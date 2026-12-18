"""
Patient-wise training pipeline for the 1D CNN ECG arrhythmia classifier.

Key guarantees:
- Strict patient-wise train / validation / test separation (zero leakage;
  MIT-BIH records 201 and 202 from the same subject are kept together).
- Reproducible split metadata persisted for independent evaluation.
- Class imbalance handled via smoothed balanced class weights.
- Supports checkpoint saving, early stopping, LR scheduling, and resume.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from data_loader import AAMI_CLASSES, DEFAULT_PROCESSED_DIR, PROJECT_ROOT
from model import (
    CNNConfig,
    build_ecg_cnn,
    generate_cnn_architecture_diagram,
    generate_system_architecture_diagram,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train")

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_GRAPHS_DIR = PROJECT_ROOT / "results" / "graphs"
DEFAULT_ARCH_DIR = PROJECT_ROOT / "architecture"


def _record_to_patient_group(record_id: str) -> str:
    """Group MIT-BIH records belonging to the same human subject (201 & 202)."""
    if record_id in {"201", "202"}:
        return "201_202"
    return record_id


def create_patient_wise_splits(
    y: np.ndarray,
    record_ids: np.ndarray,
    train_ratio: float = 0.68,
    val_ratio: float = 0.14,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """
    Create deterministic, stratified, patient-wise train/val/test record splits.

    Assigns whole patient groups so that every split contains samples from all
    5 AAMI classes while matching target proportions as closely as possible.
    """
    if not (0.4 <= train_ratio <= 0.85 and 0.05 <= val_ratio <= 0.3):
        raise ValueError("Invalid split ratios.")

    test_ratio = 1.0 - train_ratio - val_ratio
    if test_ratio <= 0.05:
        raise ValueError("Test split ratio must be > 0.05.")

    n_classes = len(AAMI_CLASSES)
    unique_records = sorted(set(str(r) for r in record_ids))

    # Build per-patient-group class count vectors
    group_records: Dict[str, List[str]] = {}
    group_counts: Dict[str, np.ndarray] = {}
    for rec in unique_records:
        grp = _record_to_patient_group(rec)
        group_records.setdefault(grp, []).append(rec)
        mask = record_ids == rec
        counts = np.bincount(y[mask], minlength=n_classes).astype(np.float64)
        group_counts[grp] = group_counts.get(grp, np.zeros(n_classes)) + counts

    total_counts = np.sum(list(group_counts.values()), axis=0)
    target_ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    target_counts = {k: total_counts * r for k, r in target_ratios.items()}

    # Sort patient groups by rarity-weighted informativeness so minority-rich patients
    # are distributed across train/val/test before large N-only patients.
    rarity_weights = 1.0 / np.maximum(total_counts, 1.0)
    rng = np.random.default_rng(seed)
    groups = list(group_counts.keys())
    rng.shuffle(groups)
    groups.sort(
        key=lambda g: float(np.sum((group_counts[g] > 0) * rarity_weights * 1e4)
                            + np.sum(group_counts[g] * rarity_weights)),
        reverse=True,
    )

    split_groups: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    split_counts: Dict[str, np.ndarray] = {
        k: np.zeros(n_classes, dtype=np.float64) for k in ("train", "val", "test")
    }

    for grp in groups:
        g_cnt = group_counts[grp]
        best_split = None
        best_cost = float("inf")

        for sp in ("train", "val", "test"):
            # Simulated relative squared error across all 5 classes
            sim_counts = {k: split_counts[k].copy() for k in ("train", "val", "test")}
            sim_counts[sp] += g_cnt

            cost = 0.0
            for k in ("train", "val", "test"):
                denom = np.maximum(target_counts[k], 1.0)
                rel_err = (sim_counts[k] - target_counts[k]) / denom
                cost += float(np.sum(rel_err ** 2))
                # Penalize any split still missing a class that exists in dataset
                missing = np.sum((total_counts > 0) & (sim_counts[k] == 0))
                cost += 5.0 * float(missing)

            if cost < best_cost:
                best_cost = cost
                best_split = sp

        assert best_split is not None
        split_groups[best_split].append(grp)
        split_counts[best_split] += g_cnt

    split_records = {
        sp: sorted(rec for grp in split_groups[sp] for rec in group_records[grp])
        for sp in ("train", "val", "test")
    }

    # Sanity verification of zero patient overlap
    train_set = set(split_records["train"])
    val_set = set(split_records["val"])
    test_set = set(split_records["test"])
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    return split_records


def compute_smoothed_class_weights(
    y_train: np.ndarray,
    num_classes: int = 5,
    power: float = 0.65,
    max_weight: float = 15.0,
) -> Dict[int, float]:
    """
    Compute smoothed inverse-frequency class weights:
        w_c = ((N_total / (K * N_c)) ** power).
    Prevents minority classes (S, F) from being ignored while avoiding gradient
    instability caused by extreme (>100x) unclipped weights.
    """
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    total = float(len(y_train))
    raw_weights = np.where(
        counts > 0,
        (total / (num_classes * np.maximum(counts, 1.0))) ** power,
        1.0,
    )
    raw_weights = np.clip(raw_weights, 0.2, max_weight)
    return {int(cls_idx): float(w) for cls_idx, w in enumerate(raw_weights)}


def augment_training_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    min_samples_per_class: int = 3500,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply physiologically plausible time-shift, amplitude jitter, and Gaussian noise
    augmentation strictly on the training split to reduce patient-specific overfitting
    and improve generalization on underrepresented arrhythmia classes (S, F).
    """
    rng = np.random.default_rng(seed)
    aug_X_list: List[np.ndarray] = []
    aug_y_list: List[np.ndarray] = []

    # Gentle jitter on a copy of majority beats + targeted minority oversampling
    for cls_idx in range(len(AAMI_CLASSES)):
        cls_mask = y_train == cls_idx
        cls_X = X_train[cls_mask]
        n_orig = len(cls_X)
        if n_orig == 0:
            continue

        aug_X_list.append(cls_X)
        aug_y_list.append(np.full(n_orig, cls_idx, dtype=np.int64))

        n_needed = max(0, min_samples_per_class - n_orig)
        if n_needed > 0:
            pick_idx = rng.integers(0, n_orig, size=n_needed)
            synth = cls_X[pick_idx].copy()
            for i in range(n_needed):
                shift = int(rng.integers(-5, 6))
                if shift != 0:
                    synth[i, :, 0] = np.roll(synth[i, :, 0], shift)
                    if shift > 0:
                        synth[i, :shift, 0] = synth[i, shift, 0]
                    else:
                        synth[i, shift:, 0] = synth[i, shift - 1, 0]
                scale = float(rng.uniform(0.90, 1.10))
                noise = rng.normal(0.0, 0.03, size=synth.shape[1]).astype(np.float32)
                beat = synth[i, :, 0] * scale + noise
                # Re-normalize so augmented beat matches training/inference Z-score invariant
                std = float(np.std(beat))
                if std > 1e-6:
                    beat = (beat - float(np.mean(beat))) / std
                synth[i, :, 0] = beat
            aug_X_list.append(synth)
            aug_y_list.append(np.full(n_needed, cls_idx, dtype=np.int64))

    X_out = np.vstack(aug_X_list).astype(np.float32)
    y_out = np.concatenate(aug_y_list).astype(np.int64)
    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm]


def plot_training_history(history_dict: Dict[str, List[float]], output_path: Path) -> Path:
    """Save side-by-side training/validation accuracy and loss curves."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = np.arange(1, len(history_dict["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(epochs, history_dict["accuracy"], "o-", label="Train Accuracy", color="#1f77b4", linewidth=2)
    ax1.plot(epochs, history_dict["val_accuracy"], "s-", label="Validation Accuracy", color="#2ca02c", linewidth=2)
    ax1.set_title("1D CNN Training & Validation Accuracy", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history_dict["loss"], "o-", label="Train Loss", color="#d62728", linewidth=2)
    ax2.plot(epochs, history_dict["val_loss"], "s-", label="Validation Loss", color="#ff7f0e", linewidth=2)
    ax2.set_title("1D CNN Training & Validation Loss", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Sparse Categorical Cross-Entropy")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def load_processed_dataset(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load preprocessed heartbeat array X, integer labels y, and record_ids."""
    npz_path = Path(processed_dir) / "mitbih_beats.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at {npz_path}. Run `python src/heartbeat_segmentation.py` first."
        )
    data = np.load(npz_path, allow_pickle=False)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    record_ids = data["record_ids"]
    return X, y, record_ids


def train_model(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    graphs_dir: Path = DEFAULT_GRAPHS_DIR,
    arch_dir: Path = DEFAULT_ARCH_DIR,
    epochs: int = 35,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    dropout_rate: float = 0.4,
    weight_power: float = 0.65,
    augment: bool = False,
    seed: int = 42,
    resume: bool = False,
) -> Dict[str, object]:
    """Train the 1D CNN on patient-wise splits and save best checkpoint & history."""
    tf.keras.utils.set_random_seed(seed)
    models_dir = Path(models_dir)
    graphs_dir = Path(graphs_dir)
    arch_dir = Path(arch_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    arch_dir.mkdir(parents=True, exist_ok=True)

    X, y, record_ids = load_processed_dataset(processed_dir)
    X = np.expand_dims(X, axis=-1)  # (N, 256, 1)

    split_path = Path(processed_dir) / "patient_splits.json"
    if split_path.is_file():
        with open(split_path, "r", encoding="utf-8") as f:
            splits = json.load(f)
        logger.info("Loaded existing patient-wise splits from %s", split_path)
    else:
        splits = create_patient_wise_splits(y, record_ids, seed=seed)
        with open(split_path, "w", encoding="utf-8") as f:
            json.dump(splits, f, indent=2)
        logger.info("Created and saved patient-wise splits to %s", split_path)

    train_mask = np.isin(record_ids, splits["train"])
    val_mask = np.isin(record_ids, splits["val"])
    test_mask = np.isin(record_ids, splits["test"])

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    def _counts_dict(arr: np.ndarray) -> Dict[str, int]:
        return {cls: int(np.sum(arr == i)) for i, cls in enumerate(AAMI_CLASSES)}

    logger.info("Train beats (raw): %d (%d records) | %s", len(y_train), len(splits["train"]), _counts_dict(y_train))
    logger.info("Val beats:         %d (%d records) | %s", len(y_val), len(splits["val"]), _counts_dict(y_val))
    logger.info("Test beats:        %d (%d records) | %s", len(y_test), len(splits["test"]), _counts_dict(y_test))

    if augment:
        X_train_fit, y_train_fit = augment_training_data(X_train, y_train, min_samples_per_class=3500, seed=seed)
        logger.info("Train beats (aug): %d | %s", len(y_train_fit), _counts_dict(y_train_fit))
    else:
        X_train_fit, y_train_fit = X_train, y_train

    class_weights = compute_smoothed_class_weights(
        y_train_fit, num_classes=len(AAMI_CLASSES), power=weight_power
    )
    logger.info("Class weights (power=%.2f): %s", weight_power, class_weights)

    cfg = CNNConfig(
        input_length=X.shape[1],
        num_classes=len(AAMI_CLASSES),
        learning_rate=learning_rate,
        dropout_rate=dropout_rate,
    )

    best_model_path = models_dir / "best_ecg_model.keras"
    history_json_path = models_dir / "training_history.json"
    initial_epoch = 0
    prior_history: Dict[str, List[float]] = {}

    if resume and best_model_path.is_file():
        logger.info("Resuming training from checkpoint %s", best_model_path)
        model = keras.models.load_model(best_model_path)
        if history_json_path.is_file():
            with open(history_json_path, "r", encoding="utf-8") as f:
                prior_history = json.load(f)
            initial_epoch = len(prior_history.get("loss", []))
    else:
        model = build_ecg_cnn(cfg)

    model.summary(print_fn=logger.info)

    # Save architecture diagrams
    generate_system_architecture_diagram(arch_dir / "system_architecture.png")
    generate_cnn_architecture_diagram(arch_dir / "cnn_architecture.png", cfg)

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train_fit,
        y_train_fit,
        validation_data=(X_val, y_val),
        epochs=initial_epoch + epochs if resume else epochs,
        initial_epoch=initial_epoch,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )

    merged_history: Dict[str, List[float]] = {}
    for key, vals in history.history.items():
        prev = prior_history.get(key, []) if resume else []
        merged_history[key] = [float(v) for v in prev] + [float(v) for v in vals]

    with open(history_json_path, "w", encoding="utf-8") as f:
        json.dump(merged_history, f, indent=2)
    pd.DataFrame(merged_history).to_csv(models_dir / "training_history.csv", index=False)

    plot_training_history(merged_history, graphs_dir / "07_training_history.png")

    # Save split summary alongside model for reproducibility
    metadata = {
        "config": {
            "input_length": cfg.input_length,
            "num_classes": cfg.num_classes,
            "conv_filters": list(cfg.conv_filters),
            "kernel_sizes": list(cfg.kernel_sizes),
            "pool_size": cfg.pool_size,
            "dropout_rate": cfg.dropout_rate,
            "dense_units": cfg.dense_units,
            "learning_rate": cfg.learning_rate,
            "l2_reg": cfg.l2_reg,
            "batch_size": batch_size,
            "weight_power": weight_power,
            "seed": seed,
        },
        "splits": splits,
        "split_beat_counts": {
            "train": _counts_dict(y_train),
            "val": _counts_dict(y_val),
            "test": _counts_dict(y_test),
        },
        "class_weights": {AAMI_CLASSES[k]: round(v, 4) for k, v in class_weights.items()},
        "epochs_completed": len(merged_history.get("loss", [])),
        "best_val_loss": float(min(merged_history["val_loss"])),
        "best_val_accuracy": float(max(merged_history["val_accuracy"])),
    }
    with open(models_dir / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Training finished. Best model saved at %s", best_model_path)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 1D CNN on patient-wise MIT-BIH splits.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--graphs-dir", type=Path, default=DEFAULT_GRAPHS_DIR)
    parser.add_argument("--arch-dir", type=Path, default=DEFAULT_ARCH_DIR)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--weight-power", type=float, default=0.65)
    parser.add_argument("--augment", action="store_true", help="Enable minority beat augmentation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from saved best_ecg_model.keras.")
    args = parser.parse_args()

    meta = train_model(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        graphs_dir=args.graphs_dir,
        arch_dir=args.arch_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        dropout_rate=args.dropout,
        weight_power=args.weight_power,
        augment=args.augment,
        seed=args.seed,
        resume=args.resume,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
