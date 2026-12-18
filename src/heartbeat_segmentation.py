"""
Heartbeat segmentation, dataset creation, and Exploratory Data Analysis (EDA).

Segments preprocessed ECG signals into fixed-length windows around R-peaks,
applies per-beat Z-score normalization, saves the processed dataset with
patient/record IDs for leak-free splitting, and generates all EDA & signal plots.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_loader import (
    AAMI_CLASSES,
    AAMI_CLASS_DESCRIPTIONS,
    CLASS_TO_INDEX,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    MITBIH_RECORDS,
    PROJECT_ROOT,
    download_mitbih,
    load_record,
)
from preprocessing import (
    TARGET_FS,
    generate_preprocessing_plots,
    normalize_beat,
    preprocess_ecg_signal,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("heartbeat_segmentation")

PRE_R_SAMPLES = 90    # 250 ms before R-peak at 360 Hz (P-wave & PR interval)
POST_R_SAMPLES = 166  # 461 ms after R-peak at 360 Hz (QRS, ST segment, T-wave)
SEGMENT_LENGTH = PRE_R_SAMPLES + POST_R_SAMPLES  # 256 samples (~0.711 s)
MIN_BEAT_STD = 1e-6

DEFAULT_GRAPHS_DIR = PROJECT_ROOT / "results" / "graphs"


def segment_single_signal(
    filtered_ecg: np.ndarray,
    r_peaks: np.ndarray,
    pre_samples: int = PRE_R_SAMPLES,
    post_samples: int = POST_R_SAMPLES,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract fixed-length heartbeat segments centered around ``r_peaks``.

    Returns:
        segments: float32 array of shape (M, pre_samples + post_samples)
        valid_peak_indices: int64 array of R-peak sample indices kept
        kept_mask: boolean mask over input ``r_peaks`` indicating which peaks were kept
    """
    sig = np.asarray(filtered_ecg, dtype=np.float32)
    peaks = np.asarray(r_peaks, dtype=np.int64)
    n_total = len(sig)
    win_len = pre_samples + post_samples

    segments: List[np.ndarray] = []
    valid_peaks: List[int] = []
    kept_mask = np.zeros(len(peaks), dtype=bool)

    for idx, r_pos in enumerate(peaks):
        start = int(r_pos) - pre_samples
        end = int(r_pos) + post_samples
        if start < 0 or end > n_total:
            continue
        seg = sig[start:end]
        if len(seg) != win_len or not np.all(np.isfinite(seg)):
            continue
        if float(np.std(seg)) < MIN_BEAT_STD:
            continue
        if normalize:
            seg = normalize_beat(seg)
        segments.append(seg)
        valid_peaks.append(int(r_pos))
        kept_mask[idx] = True

    if not segments:
        return (
            np.empty((0, win_len), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            kept_mask,
        )

    return (
        np.vstack(segments).astype(np.float32),
        np.asarray(valid_peaks, dtype=np.int64),
        kept_mask,
    )


def _save_segmented_samples_plot(
    X: np.ndarray,
    y: np.ndarray,
    graphs_dir: Path,
) -> Path:
    """Save a visualization of segmented heartbeat windows and class-averaged morphologies."""
    time_ms = (np.arange(SEGMENT_LENGTH) - PRE_R_SAMPLES) * (1000.0 / TARGET_FS)

    # 1. Segmented normal & ectopic sample grid
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    axes_flat = axes.ravel()
    rng = np.random.default_rng(42)

    for cls_idx, cls_name in enumerate(AAMI_CLASSES):
        ax = axes_flat[cls_idx]
        cls_indices = np.flatnonzero(y == cls_idx)
        if len(cls_indices) > 0:
            pick = rng.choice(cls_indices, size=min(8, len(cls_indices)), replace=False)
            for idx in pick:
                ax.plot(time_ms, X[idx], alpha=0.55, linewidth=1.0)
            ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9, label="R-peak")
        ax.set_title(f"Class {cls_name}: {AAMI_CLASS_DESCRIPTIONS[cls_name]} (n={len(cls_indices):,})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Time relative to R-peak (ms)")
        ax.set_ylabel("Normalized Amplitude")
        ax.grid(alpha=0.3)

    # 6th subplot: overlay of class mean waveforms
    ax_mean = axes_flat[5]
    colors = ["#1f77b4", "#ff7f0e", "#d62728", "#9467bd", "#2ca02c"]
    for cls_idx, cls_name in enumerate(AAMI_CLASSES):
        cls_indices = np.flatnonzero(y == cls_idx)
        if len(cls_indices) > 0:
            mean_wave = np.mean(X[cls_indices], axis=0)
            ax_mean.plot(time_ms, mean_wave, color=colors[cls_idx], linewidth=1.8, label=f"{cls_name}")
    ax_mean.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax_mean.set_title("Mean Beat Morphology Across All 5 Classes", fontsize=10, fontweight="bold")
    ax_mean.set_xlabel("Time relative to R-peak (ms)")
    ax_mean.set_ylabel("Normalized Amplitude")
    ax_mean.legend(loc="upper right", fontsize=8)
    ax_mean.grid(alpha=0.3)

    plt.tight_layout()
    seg_path = graphs_dir / "03_segmented_heartbeats.png"
    fig.savefig(seg_path, dpi=200)
    plt.close(fig)

    # 2. Five-class canonical waveform comparison (mean ± 1 SD + single representative sample)
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), sharey=True)
    for cls_idx, cls_name in enumerate(AAMI_CLASSES):
        ax = axes[cls_idx]
        cls_indices = np.flatnonzero(y == cls_idx)
        if len(cls_indices) > 0:
            cls_beats = X[cls_indices]
            mean_wave = np.mean(cls_beats, axis=0)
            std_wave = np.std(cls_beats, axis=0)
            sample_wave = cls_beats[0]
            ax.fill_between(
                time_ms,
                mean_wave - std_wave,
                mean_wave + std_wave,
                color=colors[cls_idx],
                alpha=0.2,
                label="±1 SD",
            )
            ax.plot(time_ms, mean_wave, color=colors[cls_idx], linewidth=2.0, label="Mean")
            ax.plot(time_ms, sample_wave, color="#222222", linewidth=0.9, linestyle=":", label="Sample")
        ax.axvline(0.0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(f"{cls_name} — {AAMI_CLASS_DESCRIPTIONS[cls_name]}", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Time (ms)")
        if cls_idx == 0:
            ax.set_ylabel("Z-Score Amplitude")
        ax.legend(loc="upper right", fontsize=7.5)
        ax.grid(alpha=0.3)

    plt.suptitle("Representative Waveforms & Variability Across AAMI Heartbeat Categories", fontsize=12, fontweight="bold")
    plt.tight_layout()
    five_cls_path = graphs_dir / "04_five_class_waveforms.png"
    fig.savefig(five_cls_path, dpi=200)
    plt.close(fig)

    return seg_path


def _save_eda_plots(
    y: np.ndarray,
    record_df: pd.DataFrame,
    rr_intervals_ms: np.ndarray,
    graphs_dir: Path,
) -> None:
    """Save class distribution and signal/record length EDA charts."""
    # Class distribution chart (linear + percentage labels)
    counts = [int(np.sum(y == idx)) for idx in range(len(AAMI_CLASSES))]
    total = max(1, int(len(y)))
    percentages = [100.0 * c / total for c in counts]
    colors = ["#1f77b4", "#ff7f0e", "#d62728", "#9467bd", "#2ca02c"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    bars1 = ax1.bar(AAMI_CLASSES, counts, color=colors, edgecolor="black", alpha=0.9)
    ax1.set_title("MIT-BIH Heartbeat Class Distribution (Linear Scale)", fontweight="bold")
    ax1.set_xlabel("AAMI Heartbeat Category")
    ax1.set_ylabel("Number of Heartbeats")
    ax1.grid(axis="y", alpha=0.3)
    for bar, c, pct in zip(bars1, counts, percentages):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + total * 0.01,
            f"{c:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax1.set_ylim(0, max(counts) * 1.18)

    bars2 = ax2.bar(AAMI_CLASSES, counts, color=colors, edgecolor="black", alpha=0.9)
    ax2.set_yscale("log")
    ax2.set_title("MIT-BIH Heartbeat Class Distribution (Log Scale)", fontweight="bold")
    ax2.set_xlabel("AAMI Heartbeat Category")
    ax2.set_ylabel("Number of Heartbeats (log10)")
    ax2.grid(axis="y", which="both", alpha=0.3)
    for bar, c in zip(bars2, counts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.15,
            f"{c:,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax2.set_ylim(1, max(counts) * 3.0)

    plt.tight_layout()
    fig.savefig(graphs_dir / "05_class_distribution.png", dpi=200)
    plt.close(fig)

    # Record-level beat count & RR-interval length analysis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    x_pos = np.arange(len(record_df))
    ax1.bar(x_pos, record_df["kept_beats"], color="#1f77b4", alpha=0.85)
    ax1.set_title(f"Heartbeats Extracted per MIT-BIH Record (n={len(record_df)} records)", fontweight="bold")
    ax1.set_xlabel("Record ID")
    ax1.set_ylabel("Segmented Heartbeats")
    ax1.set_xticks(x_pos[::2])
    ax1.set_xticklabels(record_df["record_id"].iloc[::2], rotation=60, fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    if len(rr_intervals_ms) > 0:
        clipped_rr = rr_intervals_ms[(rr_intervals_ms >= 200) & (rr_intervals_ms <= 2000)]
        ax2.hist(clipped_rr, bins=60, color="#2ca02c", edgecolor="black", alpha=0.8)
        ax2.axvline(np.median(clipped_rr), color="#d62728", linestyle="--", linewidth=1.5,
                    label=f"Median RR: {np.median(clipped_rr):.1f} ms")
        ax2.set_title("RR-Interval Length Distribution (200 - 2000 ms)", fontweight="bold")
        ax2.set_xlabel("RR Interval (ms)")
        ax2.set_ylabel("Beat Count")
        ax2.legend()
        ax2.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(graphs_dir / "06_records_and_length_analysis.png", dpi=200)
    plt.close(fig)


def build_processed_dataset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    graphs_dir: Path = DEFAULT_GRAPHS_DIR,
    records: Optional[List[str]] = None,
    download_if_missing: bool = True,
) -> Dict[str, object]:
    """
    Download (if needed), preprocess, segment, normalize, and persist the MIT-BIH
    5-class heartbeat dataset along with EDA statistics and visualizations.
    """
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    graphs_dir = Path(graphs_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    target_records = records or MITBIH_RECORDS
    if download_if_missing:
        download_mitbih(raw_dir=raw_dir, records=target_records)

    all_X: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    all_rec_ids: List[np.ndarray] = []
    all_rr_ms: List[np.ndarray] = []
    record_rows: List[Dict[str, object]] = []
    plotted_preprocessing = False

    for rec_id in target_records:
        rec = load_record(rec_id, raw_dir=raw_dir)
        raw_sig = rec["signal"]
        fs = rec["fs"]
        beat_samples = rec["beat_samples"]
        beat_classes = rec["beat_classes"]

        filtered_sig = preprocess_ecg_signal(raw_sig, fs=fs, target_fs=TARGET_FS)

        # Scale beat sample indices if original fs differed from TARGET_FS
        if abs(fs - TARGET_FS) >= 1e-6:
            scaled_peaks = np.round(beat_samples * (TARGET_FS / fs)).astype(np.int64)
        else:
            scaled_peaks = beat_samples

        if not plotted_preprocessing and rec_id == "100":
            generate_preprocessing_plots(
                raw_signal=raw_sig,
                fs=fs,
                annotated_peaks=beat_samples,
                output_dir=graphs_dir,
                record_id=rec_id,
                duration_sec=10.0,
            )
            plotted_preprocessing = True

        beats, valid_peaks, kept_mask = segment_single_signal(
            filtered_ecg=filtered_sig,
            r_peaks=scaled_peaks,
            pre_samples=PRE_R_SAMPLES,
            post_samples=POST_R_SAMPLES,
            normalize=True,
        )

        kept_classes = [cls for cls, keep in zip(beat_classes, kept_mask) if keep]
        labels = np.asarray([CLASS_TO_INDEX[c] for c in kept_classes], dtype=np.int64)

        if len(valid_peaks) > 1:
            rr_ms = np.diff(valid_peaks) * (1000.0 / TARGET_FS)
            all_rr_ms.append(rr_ms)

        all_X.append(beats)
        all_y.append(labels)
        all_rec_ids.append(np.full(len(labels), rec_id, dtype="<U8"))

        cls_counts = {c: int(np.sum(labels == CLASS_TO_INDEX[c])) for c in AAMI_CLASSES}
        record_rows.append({
            "record_id": rec_id,
            "lead_name": rec["lead_name"],
            "fs": fs,
            "n_samples": rec["n_samples"],
            "duration_sec": round(rec["duration_sec"], 2),
            "annotated_beats": len(beat_samples),
            "kept_beats": int(len(labels)),
            "dropped_boundary_or_flat": int(len(beat_samples) - len(labels)),
            **cls_counts,
        })
        logger.info(
            "Record %s (%s): kept %d / %d beats | %s",
            rec_id,
            rec["lead_name"],
            len(labels),
            len(beat_samples),
            cls_counts,
        )

    if not plotted_preprocessing and target_records:
        first_rec = load_record(target_records[0], raw_dir=raw_dir)
        generate_preprocessing_plots(
            raw_signal=first_rec["signal"],
            fs=first_rec["fs"],
            annotated_peaks=first_rec["beat_samples"],
            output_dir=graphs_dir,
            record_id=target_records[0],
            duration_sec=10.0,
        )

    X = np.vstack(all_X).astype(np.float32)
    y = np.concatenate(all_y).astype(np.int64)
    record_ids = np.concatenate(all_rec_ids)
    rr_intervals_ms = np.concatenate(all_rr_ms) if all_rr_ms else np.array([], dtype=np.float64)

    record_df = pd.DataFrame(record_rows)
    record_csv_path = processed_dir / "record_summary.csv"
    record_df.to_csv(record_csv_path, index=False)

    npz_path = processed_dir / "mitbih_beats.npz"
    np.savez_compressed(
        npz_path,
        X=X,
        y=y,
        record_ids=record_ids,
        aami_classes=np.asarray(AAMI_CLASSES),
        pre_samples=np.int64(PRE_R_SAMPLES),
        post_samples=np.int64(POST_R_SAMPLES),
        fs=np.float64(TARGET_FS),
    )

    _save_segmented_samples_plot(X, y, graphs_dir)
    _save_eda_plots(y, record_df, rr_intervals_ms, graphs_dir)

    class_counts = {cls: int(np.sum(y == CLASS_TO_INDEX[cls])) for cls in AAMI_CLASSES}
    summary = {
        "n_records": int(len(record_df)),
        "total_beats": int(len(y)),
        "segment_length_samples": int(SEGMENT_LENGTH),
        "segment_length_ms": round(SEGMENT_LENGTH * 1000.0 / TARGET_FS, 2),
        "sampling_rate_hz": float(TARGET_FS),
        "pre_r_samples": int(PRE_R_SAMPLES),
        "post_r_samples": int(POST_R_SAMPLES),
        "class_counts": class_counts,
        "median_rr_ms": round(float(np.median(rr_intervals_ms)), 2) if len(rr_intervals_ms) else None,
        "mean_signal_duration_sec": round(float(record_df["duration_sec"].mean()), 2),
        "npz_path": str(npz_path),
    }
    with open(processed_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Saved processed dataset to %s (%s, %d beats).", npz_path, X.shape, len(y))
    logger.info("Class counts: %s", class_counts)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed MIT-BIH heartbeat dataset & EDA plots.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--graphs-dir", type=Path, default=DEFAULT_GRAPHS_DIR)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    summary = build_processed_dataset(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        graphs_dir=args.graphs_dir,
        download_if_missing=not args.no_download,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
