"""
Independent ECG arrhythmia prediction module.

Loads ``models/best_ecg_model.keras``, applies the exact preprocessing,
segmentation, and Z-score normalization pipeline used during training,
and returns predicted AAMI heartbeat categories with class probabilities.

Note: Educational and research tool only; not a clinical diagnostic system.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy import signal as sp_signal
from tensorflow import keras

from data_loader import AAMI_CLASSES, AAMI_CLASS_DESCRIPTIONS, DEFAULT_RAW_DIR, PROJECT_ROOT, load_record
from heartbeat_segmentation import (
    POST_R_SAMPLES,
    PRE_R_SAMPLES,
    SEGMENT_LENGTH,
    segment_single_signal,
)
from preprocessing import (
    TARGET_FS,
    detect_r_peaks,
    normalize_beat,
    normalize_beats,
    preprocess_ecg_signal,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("predict")

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_ecg_model.keras"


class ECGArrhythmiaPredictor:
    """Wrapper around the trained 1D CNN model for single-beat and full-recording inference."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. Run `python src/train.py` first."
            )
        self.model = keras.models.load_model(self.model_path)
        input_shape = self.model.input_shape
        self.expected_length = int(input_shape[1]) if input_shape[1] else SEGMENT_LENGTH

    def _prepare_single_beat(
        self,
        ecg_segment: np.ndarray,
        fs: float = TARGET_FS,
        apply_preprocessing: bool = True,
        already_normalized: bool = False,
    ) -> np.ndarray:
        """Apply identical preprocessing, length alignment (256 samples), and Z-score normalization."""
        arr = np.asarray(ecg_segment, dtype=np.float64).ravel()
        if arr.size < 16:
            raise ValueError(f"ECG segment too short ({arr.size} samples); expected >= 16 samples.")

        if apply_preprocessing and not already_normalized:
            arr = preprocess_ecg_signal(arr, fs=fs, target_fs=TARGET_FS)
        elif abs(fs - TARGET_FS) >= 1e-6:
            new_len = max(1, int(round(len(arr) * (TARGET_FS / fs))))
            arr = sp_signal.resample(arr, new_len)

        if len(arr) != self.expected_length:
            arr = sp_signal.resample(arr, self.expected_length)

        if not already_normalized:
            arr = normalize_beat(arr)
        else:
            arr = arr.astype(np.float32)

        return arr

    def predict_beat(
        self,
        ecg_segment: np.ndarray,
        fs: float = TARGET_FS,
        apply_preprocessing: bool = True,
        already_normalized: bool = False,
    ) -> Dict[str, object]:
        """
        Predict the AAMI heartbeat class for a single heartbeat segment.

        Returns class label, human-readable description, confidence, and all 5 probabilities.
        """
        prepared = self._prepare_single_beat(
            ecg_segment=ecg_segment,
            fs=fs,
            apply_preprocessing=apply_preprocessing,
            already_normalized=already_normalized,
        )
        model_input = prepared.reshape(1, self.expected_length, 1)
        probs = self.model.predict(model_input, verbose=0)[0]

        pred_idx = int(np.argmax(probs))
        pred_cls = AAMI_CLASSES[pred_idx]
        prob_dict = {cls: round(float(probs[i]), 6) for i, cls in enumerate(AAMI_CLASSES)}

        return {
            "predicted_class": pred_cls,
            "description": AAMI_CLASS_DESCRIPTIONS[pred_cls],
            "confidence": round(float(probs[pred_idx]), 6),
            "probabilities": prob_dict,
            "processed_beat": prepared,
        }

    def predict_beats_batch(
        self,
        beats: np.ndarray,
        already_normalized: bool = True,
    ) -> List[Dict[str, object]]:
        """Run batched inference on already segmented beats of shape (N, 256)."""
        arr = np.asarray(beats, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[:, :, 0]
        if arr.ndim != 2 or arr.shape[1] != self.expected_length:
            raise ValueError(f"Expected beats of shape (N, {self.expected_length}), got {arr.shape}.")

        if not already_normalized:
            arr = normalize_beats(arr)

        probs_all = self.model.predict(arr[..., np.newaxis], batch_size=256, verbose=0)
        results: List[Dict[str, object]] = []
        for probs in probs_all:
            pred_idx = int(np.argmax(probs))
            pred_cls = AAMI_CLASSES[pred_idx]
            results.append({
                "predicted_class": pred_cls,
                "description": AAMI_CLASS_DESCRIPTIONS[pred_cls],
                "confidence": round(float(probs[pred_idx]), 6),
                "probabilities": {cls: round(float(probs[i]), 6) for i, cls in enumerate(AAMI_CLASSES)},
            })
        return results

    def predict_recording(
        self,
        raw_ecg: np.ndarray,
        fs: float = TARGET_FS,
        r_peaks: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        """
        Preprocess a continuous ECG recording, detect R-peaks (unless supplied),
        segment all valid heartbeats, and classify every beat.
        """
        filtered = preprocess_ecg_signal(raw_ecg, fs=fs, target_fs=TARGET_FS)
        if r_peaks is None:
            peaks = detect_r_peaks(filtered, fs=TARGET_FS)
        else:
            peaks = np.asarray(r_peaks, dtype=np.int64)
            if abs(fs - TARGET_FS) >= 1e-6:
                peaks = np.round(peaks * (TARGET_FS / fs)).astype(np.int64)

        beats, valid_peaks, _ = segment_single_signal(
            filtered_ecg=filtered,
            r_peaks=peaks,
            pre_samples=PRE_R_SAMPLES,
            post_samples=POST_R_SAMPLES,
            normalize=True,
        )

        if len(beats) == 0:
            return {
                "filtered_signal": filtered,
                "fs": TARGET_FS,
                "r_peaks": valid_peaks,
                "beats": beats,
                "predictions": [],
                "class_counts": {c: 0 for c in AAMI_CLASSES},
            }

        predictions = self.predict_beats_batch(beats, already_normalized=True)
        class_counts = {c: 0 for c in AAMI_CLASSES}
        for p in predictions:
            class_counts[p["predicted_class"]] += 1

        return {
            "filtered_signal": filtered,
            "fs": TARGET_FS,
            "r_peaks": valid_peaks,
            "beats": beats,
            "predictions": predictions,
            "class_counts": class_counts,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict ECG heartbeat arrhythmia class.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--csv", type=Path, default=None, help="Path to 1-column CSV/TXT ECG signal.")
    parser.add_argument("--fs", type=float, default=TARGET_FS, help="Sampling rate (Hz) of CSV signal.")
    parser.add_argument("--record", type=str, default=None, help="Optional MIT-BIH record ID (e.g. 100).")
    parser.add_argument("--beat-index", type=int, default=0, help="Beat index within MIT-BIH record.")
    args = parser.parse_args()

    predictor = ECGArrhythmiaPredictor(model_path=args.model)

    if args.csv is not None:
        sig = np.loadtxt(args.csv, delimiter=",").ravel()
        if len(sig) <= SEGMENT_LENGTH * 2:
            out = predictor.predict_beat(sig, fs=args.fs, apply_preprocessing=True)
            out_print = {k: v for k, v in out.items() if k != "processed_beat"}
            print(json.dumps(out_print, indent=2))
        else:
            out = predictor.predict_recording(sig, fs=args.fs)
            summary = {
                "total_beats_detected": len(out["predictions"]),
                "class_counts": out["class_counts"],
                "first_5_predictions": out["predictions"][:5],
            }
            print(json.dumps(summary, indent=2))
    elif args.record is not None:
        rec = load_record(args.record, raw_dir=DEFAULT_RAW_DIR)
        filtered = preprocess_ecg_signal(rec["signal"], fs=rec["fs"], target_fs=TARGET_FS)
        beats, valid_peaks, kept_mask = segment_single_signal(filtered, rec["beat_samples"], normalize=True)
        kept_labels = [c for c, keep in zip(rec["beat_classes"], kept_mask) if keep]
        idx = min(max(0, args.beat_index), len(beats) - 1)
        out = predictor.predict_beat(beats[idx], fs=TARGET_FS, apply_preprocessing=False, already_normalized=True)
        out_print = {
            "record_id": args.record,
            "beat_index": idx,
            "r_peak_sample": int(valid_peaks[idx]),
            "true_aami_class": kept_labels[idx],
            "predicted_class": out["predicted_class"],
            "description": out["description"],
            "confidence": out["confidence"],
            "probabilities": out["probabilities"],
        }
        print(json.dumps(out_print, indent=2))
    else:
        parser.error("Provide either --csv <file> or --record <mitbih_id>.")


if __name__ == "__main__":
    main()
