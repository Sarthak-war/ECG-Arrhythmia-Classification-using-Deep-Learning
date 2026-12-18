"""
ECG signal preprocessing pipeline using SciPy and NumPy.

Provides:
- Resampling and invalid-sample handling
- Baseline wander removal (0.5 Hz zero-phase Butterworth high-pass)
- Powerline interference suppression (60 Hz zero-phase IIR notch)
- High-frequency muscle/EMG noise reduction (40 Hz zero-phase Butterworth low-pass)
- Bandpass filtering helper (0.5 - 40 Hz)
- Pan-Tompkins-inspired R-peak detection for unlabeled ECG signals
- Per-beat Z-score normalization (shared identically between training & inference)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal

TARGET_FS = 360.0


def clean_signal(ecg: np.ndarray) -> np.ndarray:
    """Convert to 1D float64 array and linearly interpolate any NaN/Inf values."""
    arr = np.asarray(ecg, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Input ECG signal is empty.")

    invalid = ~np.isfinite(arr)
    if np.any(invalid):
        valid_idx = np.flatnonzero(~invalid)
        if valid_idx.size == 0:
            raise ValueError("Input ECG signal contains only NaN/Inf values.")
        invalid_idx = np.flatnonzero(invalid)
        arr = arr.copy()
        arr[invalid_idx] = np.interp(invalid_idx, valid_idx, arr[valid_idx])
    return arr


def resample_ecg(ecg: np.ndarray, orig_fs: float, target_fs: float = TARGET_FS) -> np.ndarray:
    """Resample an ECG signal from ``orig_fs`` to ``target_fs`` using polyphase filtering."""
    arr = clean_signal(ecg)
    if orig_fs <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {orig_fs}.")
    if abs(orig_fs - target_fs) < 1e-6:
        return arr
    new_len = max(1, int(round(len(arr) * (target_fs / orig_fs))))
    return sp_signal.resample(arr, new_len)


def remove_baseline_wander(
    ecg: np.ndarray,
    fs: float = TARGET_FS,
    cutoff_hz: float = 0.5,
    order: int = 2,
) -> np.ndarray:
    """
    Remove low-frequency baseline drift (< 0.5 Hz caused by respiration and electrode motion)
    using a zero-phase Butterworth high-pass filter.
    """
    arr = clean_signal(ecg)
    if len(arr) < 15:
        return arr - np.mean(arr)
    sos = sp_signal.butter(order, cutoff_hz, btype="highpass", fs=fs, output="sos")
    return sp_signal.sosfiltfilt(sos, arr)


def remove_powerline_noise(
    ecg: np.ndarray,
    fs: float = TARGET_FS,
    mains_hz: float = 60.0,
    quality_factor: float = 30.0,
) -> np.ndarray:
    """Suppress 50/60 Hz AC mains interference using a zero-phase IIR notch filter."""
    arr = clean_signal(ecg)
    if len(arr) < 15 or mains_hz >= fs / 2.0:
        return arr
    b, a = sp_signal.iirnotch(w0=mains_hz, Q=quality_factor, fs=fs)
    return sp_signal.filtfilt(b, a, arr)


def lowpass_filter(
    ecg: np.ndarray,
    fs: float = TARGET_FS,
    cutoff_hz: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Attenuate high-frequency EMG/muscle noise (> 40 Hz) via zero-phase Butterworth low-pass."""
    arr = clean_signal(ecg)
    nyquist = fs / 2.0
    if len(arr) < 15 or cutoff_hz >= nyquist:
        return arr
    sos = sp_signal.butter(order, cutoff_hz, btype="lowpass", fs=fs, output="sos")
    return sp_signal.sosfiltfilt(sos, arr)


def bandpass_filter(
    ecg: np.ndarray,
    fs: float = TARGET_FS,
    lowcut_hz: float = 0.5,
    highcut_hz: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter preserving P-QRS-T morphology."""
    arr = clean_signal(ecg)
    nyquist = fs / 2.0
    if len(arr) < 15 or highcut_hz >= nyquist:
        return arr
    sos = sp_signal.butter(order, [lowcut_hz, highcut_hz], btype="bandpass", fs=fs, output="sos")
    return sp_signal.sosfiltfilt(sos, arr)


def preprocess_ecg_signal(
    ecg: np.ndarray,
    fs: float = TARGET_FS,
    target_fs: float = TARGET_FS,
    mains_hz: float = 60.0,
) -> np.ndarray:
    """
    Full ECG preprocessing pipeline used identically for training and inference:
    1. Clean NaN/Inf and resample to 360 Hz if needed
    2. Remove baseline wander (0.5 Hz zero-phase high-pass)
    3. Suppress powerline noise (60 Hz zero-phase notch)
    4. Suppress high-frequency muscle/EMG noise (40 Hz zero-phase low-pass)
    """
    sig = resample_ecg(ecg, orig_fs=fs, target_fs=target_fs)
    sig = remove_baseline_wander(sig, fs=target_fs, cutoff_hz=0.5, order=2)
    sig = remove_powerline_noise(sig, fs=target_fs, mains_hz=mains_hz, quality_factor=30.0)
    sig = lowpass_filter(sig, fs=target_fs, cutoff_hz=40.0, order=4)
    return sig


def detect_r_peaks(
    filtered_ecg: np.ndarray,
    fs: float = TARGET_FS,
    min_rr_sec: float = 0.25,
) -> np.ndarray:
    """
    Detect R-peaks in a preprocessed ECG signal using a Pan-Tompkins-inspired
    QRS energy envelope and local peak refinement.
    """
    sig = clean_signal(filtered_ecg)
    if len(sig) < int(0.5 * fs):
        return np.array([], dtype=np.int64)

    # Emphasize QRS complex frequency band (5 - 15 Hz)
    qrs_band = bandpass_filter(sig, fs=fs, lowcut_hz=5.0, highcut_hz=15.0, order=2)
    diff = np.ediff1d(qrs_band, to_begin=0.0)
    squared = diff ** 2

    win_len = max(1, int(round(0.15 * fs)))
    kernel = np.ones(win_len, dtype=np.float64) / win_len
    mwi = np.convolve(squared, kernel, mode="same")

    # Robust adaptive threshold based on QRS energy distribution
    threshold = max(np.percentile(mwi, 75) * 1.2, np.mean(mwi) * 1.5, 1e-8)
    min_distance = max(1, int(round(min_rr_sec * fs)))
    coarse_peaks, _ = sp_signal.find_peaks(mwi, height=threshold, distance=min_distance)

    # Refine each coarse QRS location to the local extremum in filtered ECG
    search_radius = max(1, int(round(0.05 * fs)))
    refined: list[int] = []
    for p in coarse_peaks:
        left = max(0, p - search_radius)
        right = min(len(sig), p + search_radius + 1)
        window = sig[left:right]
        # Handle inverted leads by picking largest absolute deflection if positive peak is small
        local_idx = int(np.argmax(np.abs(window)))
        peak_pos = left + local_idx
        if not refined or (peak_pos - refined[-1]) >= min_distance:
            refined.append(peak_pos)
        elif abs(sig[peak_pos]) > abs(sig[refined[-1]]):
            refined[-1] = peak_pos

    return np.asarray(refined, dtype=np.int64)


def normalize_beat(beat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Standardize a single heartbeat segment to zero mean and unit variance.
    Ensures invariance to baseline offset and patient/electrode gain differences.
    """
    arr = np.asarray(beat, dtype=np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mean) / (std + eps)).astype(np.float32)


def normalize_beats(beats: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Vectorized per-beat Z-score normalization for shape (N, L) or (N, L, 1)."""
    arr = np.asarray(beats, dtype=np.float32)
    means = np.mean(arr, axis=1, keepdims=True)
    stds = np.std(arr, axis=1, keepdims=True)
    safe_stds = np.where(stds < eps, 1.0, stds + eps)
    normalized = (arr - means) / safe_stds
    normalized = np.where(stds < eps, 0.0, normalized)
    return normalized.astype(np.float32)


def generate_preprocessing_plots(
    raw_signal: np.ndarray,
    fs: float,
    annotated_peaks: Optional[np.ndarray],
    output_dir: Path,
    record_id: str = "100",
    duration_sec: float = 10.0,
) -> Tuple[Path, Path]:
    """
    Create and save:
    1. Raw vs baseline-corrected vs fully filtered ECG waveform plot
    2. Filtered ECG waveform with R-peaks marked
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_samples = min(len(raw_signal), int(round(duration_sec * fs)))
    raw_seg = clean_signal(raw_signal[:n_samples])
    baseline_removed = remove_baseline_wander(raw_seg, fs=fs)
    filtered_seg = preprocess_ecg_signal(raw_seg, fs=fs, target_fs=TARGET_FS)
    time_axis = np.arange(len(raw_seg)) / fs

    # Plot 1: Raw vs Filtered ECG
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(time_axis, raw_seg, color="#d62728", linewidth=1.0)
    axes[0].set_title(f"MIT-BIH Record {record_id} — 1. Raw ECG Signal (with Baseline Drift & Noise)", fontweight="bold")
    axes[0].set_ylabel("Amplitude (mV)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(time_axis, baseline_removed, color="#ff7f0e", linewidth=1.0)
    axes[1].set_title("2. After Baseline Wander Removal (0.5 Hz Zero-Phase High-Pass)", fontweight="bold")
    axes[1].set_ylabel("Amplitude (mV)")
    axes[1].grid(alpha=0.3)

    axes[2].plot(time_axis, filtered_seg, color="#1f77b4", linewidth=1.1)
    axes[2].set_title("3. Final Filtered ECG (0.5 Hz HP + 60 Hz Notch + 40 Hz LP)", fontweight="bold")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_ylabel("Amplitude (mV)")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    raw_vs_filt_path = output_dir / "01_raw_vs_filtered_ecg.png"
    fig.savefig(raw_vs_filt_path, dpi=200)
    plt.close(fig)

    # Plot 2: Filtered ECG with R-peaks marked
    detected_peaks = detect_r_peaks(filtered_seg, fs=TARGET_FS)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(time_axis, filtered_seg, color="#1f77b4", linewidth=1.1, label="Filtered ECG")

    if annotated_peaks is not None and len(annotated_peaks) > 0:
        in_win = annotated_peaks[annotated_peaks < len(filtered_seg)]
        ax.scatter(
            in_win / fs,
            filtered_seg[in_win],
            color="#2ca02c",
            s=65,
            marker="o",
            zorder=5,
            label=f"PhysioNet Annotated R-Peaks (n={len(in_win)})",
        )

    if len(detected_peaks) > 0:
        ax.scatter(
            detected_peaks / TARGET_FS,
            filtered_seg[detected_peaks],
            color="#d62728",
            s=45,
            marker="x",
            linewidths=1.8,
            zorder=6,
            label=f"Algorithmic R-Peak Detector (n={len(detected_peaks)})",
        )

    ax.set_title(f"MIT-BIH Record {record_id} — R-Peak Localization on Filtered ECG", fontweight="bold")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude (mV)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    rpeaks_path = output_dir / "02_r_peaks_detected.png"
    fig.savefig(rpeaks_path, dpi=200)
    plt.close(fig)

    return raw_vs_filt_path, rpeaks_path
