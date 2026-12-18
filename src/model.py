"""
Configurable 1D Convolutional Neural Network (1D CNN) for ECG heartbeat classification
and architecture diagram generation utilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers


@dataclass
class CNNConfig:
    """Hyperparameters for the 1D CNN ECG arrhythmia classifier."""

    input_length: int = 256
    num_classes: int = 5
    conv_filters: Tuple[int, int, int] = (32, 64, 128)
    kernel_sizes: Tuple[int, int, int] = (7, 5, 3)
    pool_size: int = 2
    dropout_rate: float = 0.4
    dense_units: int = 64
    learning_rate: float = 1e-3
    l2_reg: float = 1e-4
    label_names: Tuple[str, ...] = field(default=("N", "S", "V", "F", "Q"))


def build_ecg_cnn(config: CNNConfig | None = None) -> keras.Model:
    """
    Construct and compile the configurable 1D CNN model:
      Input -> [Conv1D -> BN -> ReLU -> MaxPool1D] x 2
            -> [Conv1D -> BN -> ReLU]
            -> GlobalAveragePooling1D -> Dropout -> Dense(ReLU) -> Dense(Softmax)
    """
    cfg = config or CNNConfig()
    reg = regularizers.l2(cfg.l2_reg) if cfg.l2_reg > 0 else None

    inputs = keras.Input(shape=(cfg.input_length, 1), name="ecg_beat_input")

    # Block 1: Low-level waveform edges, slopes, and QRS onset/offset features
    x = layers.Conv1D(
        filters=cfg.conv_filters[0],
        kernel_size=cfg.kernel_sizes[0],
        padding="same",
        use_bias=False,
        kernel_regularizer=reg,
        name="conv1d_block1",
    )(inputs)
    x = layers.BatchNormalization(name="bn_block1")(x)
    x = layers.Activation("relu", name="relu_block1")(x)
    x = layers.MaxPooling1D(pool_size=cfg.pool_size, name="maxpool_block1")(x)

    # Block 2: Intermediate P-wave, QRS width, and ST-segment patterns
    x = layers.Conv1D(
        filters=cfg.conv_filters[1],
        kernel_size=cfg.kernel_sizes[1],
        padding="same",
        use_bias=False,
        kernel_regularizer=reg,
        name="conv1d_block2",
    )(x)
    x = layers.BatchNormalization(name="bn_block2")(x)
    x = layers.Activation("relu", name="relu_block2")(x)
    x = layers.MaxPooling1D(pool_size=cfg.pool_size, name="maxpool_block2")(x)

    # Block 3: High-level discriminative arrhythmia morphology representations
    x = layers.Conv1D(
        filters=cfg.conv_filters[2],
        kernel_size=cfg.kernel_sizes[2],
        padding="same",
        use_bias=False,
        kernel_regularizer=reg,
        name="conv1d_block3",
    )(x)
    x = layers.BatchNormalization(name="bn_block3")(x)
    x = layers.Activation("relu", name="relu_block3")(x)

    # Temporal aggregation and classification head
    x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    x = layers.Dropout(rate=cfg.dropout_rate, name="dropout")(x)
    x = layers.Dense(
        units=cfg.dense_units,
        activation="relu",
        kernel_regularizer=reg,
        name="dense_hidden",
    )(x)
    outputs = layers.Dense(
        units=cfg.num_classes,
        activation="softmax",
        name="softmax_output",
    )(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="ECG_1D_CNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def generate_system_architecture_diagram(output_path: Path) -> Path:
    """Render the end-to-end system pipeline diagram to PNG."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    steps = [
        ("MIT-BIH ECG Dataset\n(PhysioNet, 48 Records @ 360 Hz)", "#e8f1fa", "#1f77b4"),
        ("WFDB Dataset Loader\n(Signal + Cardiologist .atr Annotations)", "#e8f1fa", "#1f77b4"),
        ("ECG Signal Preprocessing\n(0.5 Hz HP + 60 Hz Notch + 40 Hz LP)", "#eef7ee", "#2ca02c"),
        ("R-Peak Detection & Segmentation\n(256-sample Window: -90 / +166 around R)", "#eef7ee", "#2ca02c"),
        ("Heartbeat Dataset Creation\n(Per-Beat Z-Score + AAMI 5-Class Mapping)", "#fff5e6", "#ff7f0e"),
        ("1D CNN Deep Learning Model\n(3 Conv1D Blocks + GAP + Softmax)", "#f4ecfa", "#9467bd"),
        ("Model Training & Evaluation\n(Strict Patient-Wise Split + Class Weights)", "#f4ecfa", "#9467bd"),
        ("ECG Arrhythmia Classification\n(Independent Inference Module: N, S, V, F, Q)", "#fdecec", "#d62728"),
        ("Interactive Streamlit Dashboard\n(Signal Analysis, Prediction & Metrics)", "#e6f7f8", "#17becf"),
    ]

    fig, ax = plt.subplots(figsize=(9, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(steps) * 1.4 + 0.8)
    ax.axis("off")

    ax.text(
        5.0,
        len(steps) * 1.4 + 0.4,
        "End-to-End ECG Arrhythmia Classification System Architecture",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#111111",
    )

    box_w, box_h = 6.8, 0.92
    x0 = (10.0 - box_w) / 2.0

    for idx, (label, bg, border) in enumerate(steps):
        y_center = (len(steps) - idx) * 1.4 - 0.3
        rect = patches.FancyBboxPatch(
            (x0, y_center - box_h / 2.0),
            box_w,
            box_h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=2.0,
            edgecolor=border,
            facecolor=bg,
        )
        ax.add_patch(rect)
        ax.text(
            5.0,
            y_center,
            label,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#1a1a1a",
        )

        if idx < len(steps) - 1:
            y_next = (len(steps) - (idx + 1)) * 1.4 - 0.3
            ax.annotate(
                "",
                xy=(5.0, y_next + box_h / 2.0 + 0.05),
                xytext=(5.0, y_center - box_h / 2.0 - 0.05),
                arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#444444", mutation_scale=16),
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_cnn_architecture_diagram(output_path: Path, config: CNNConfig | None = None) -> Path:
    """Render a detailed layer-by-layer 1D CNN architecture diagram to PNG."""
    cfg = config or CNNConfig()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    l1 = cfg.input_length
    l2 = l1 // cfg.pool_size
    l3 = l2 // cfg.pool_size

    layers_spec = [
        ("Input Layer", f"Shape: ({l1}, 1) — Normalized Beat", "#e8f1fa", "#1f77b4"),
        (f"Conv1D (filters={cfg.conv_filters[0]}, k={cfg.kernel_sizes[0]})", f"Output: ({l1}, {cfg.conv_filters[0]})", "#eef7ee", "#2ca02c"),
        ("BatchNorm + ReLU", f"Output: ({l1}, {cfg.conv_filters[0]})", "#f5f5f5", "#666666"),
        (f"MaxPooling1D (pool={cfg.pool_size})", f"Output: ({l2}, {cfg.conv_filters[0]})", "#fff5e6", "#ff7f0e"),
        (f"Conv1D (filters={cfg.conv_filters[1]}, k={cfg.kernel_sizes[1]})", f"Output: ({l2}, {cfg.conv_filters[1]})", "#eef7ee", "#2ca02c"),
        ("BatchNorm + ReLU", f"Output: ({l2}, {cfg.conv_filters[1]})", "#f5f5f5", "#666666"),
        (f"MaxPooling1D (pool={cfg.pool_size})", f"Output: ({l3}, {cfg.conv_filters[1]})", "#fff5e6", "#ff7f0e"),
        (f"Conv1D (filters={cfg.conv_filters[2]}, k={cfg.kernel_sizes[2]})", f"Output: ({l3}, {cfg.conv_filters[2]})", "#eef7ee", "#2ca02c"),
        ("BatchNorm + ReLU", f"Output: ({l3}, {cfg.conv_filters[2]})", "#f5f5f5", "#666666"),
        ("GlobalAveragePooling1D", f"Output: ({cfg.conv_filters[2]},)", "#f4ecfa", "#9467bd"),
        (f"Dropout (rate={cfg.dropout_rate})", f"Output: ({cfg.conv_filters[2]},)", "#f4ecfa", "#9467bd"),
        (f"Dense (units={cfg.dense_units}, ReLU)", f"Output: ({cfg.dense_units},)", "#e6f7f8", "#17becf"),
        (f"Softmax Output ({cfg.num_classes} Classes)", "Output: (5,) -> [N, S, V, F, Q]", "#fdecec", "#d62728"),
    ]

    fig, ax = plt.subplots(figsize=(8.8, 13.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(layers_spec) * 1.15 + 0.9)
    ax.axis("off")

    ax.text(
        5.0,
        len(layers_spec) * 1.15 + 0.45,
        "1D Convolutional Neural Network (1D CNN) Architecture",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#111111",
    )

    box_w, box_h = 7.2, 0.72
    x0 = (10.0 - box_w) / 2.0

    for idx, (title, shape_txt, bg, border) in enumerate(layers_spec):
        y_c = (len(layers_spec) - idx) * 1.15 - 0.15
        rect = patches.FancyBboxPatch(
            (x0, y_c - box_h / 2.0),
            box_w,
            box_h,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            linewidth=1.8,
            edgecolor=border,
            facecolor=bg,
        )
        ax.add_patch(rect)
        ax.text(
            5.0,
            y_c + 0.11,
            title,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#111111",
        )
        ax.text(
            5.0,
            y_c - 0.16,
            shape_txt,
            ha="center",
            va="center",
            fontsize=8.8,
            color="#333333",
        )

        if idx < len(layers_spec) - 1:
            y_next = (len(layers_spec) - (idx + 1)) * 1.15 - 0.15
            ax.annotate(
                "",
                xy=(5.0, y_next + box_h / 2.0 + 0.03),
                xytext=(5.0, y_c - box_h / 2.0 - 0.03),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#444444", mutation_scale=13),
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    cfg = CNNConfig()
    model = build_ecg_cnn(cfg)
    model.summary()
    arch_dir = Path(__file__).resolve().parent.parent / "architecture"
    generate_system_architecture_diagram(arch_dir / "system_architecture.png")
    generate_cnn_architecture_diagram(arch_dir / "cnn_architecture.png", cfg)
    print(f"Architecture diagrams saved to {arch_dir}")
