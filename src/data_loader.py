"""
MIT-BIH Arrhythmia Database loader and AAMI EC57 label mapper.

Downloads (if missing) and reads ECG recordings and cardiologist annotations
from the PhysioNet MIT-BIH Arrhythmia Database using the ``wfdb`` library.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import wfdb

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("data_loader")

# Complete list of 48 half-hour records in the MIT-BIH Arrhythmia Database.
MITBIH_RECORDS: List[str] = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
]

# Five AAMI-style heartbeat superclasses in fixed class-index order.
AAMI_CLASSES: List[str] = ["N", "S", "V", "F", "Q"]
CLASS_TO_INDEX: Dict[str, int] = {cls: idx for idx, cls in enumerate(AAMI_CLASSES)}
INDEX_TO_CLASS: Dict[int, str] = {idx: cls for idx, cls in enumerate(AAMI_CLASSES)}

AAMI_CLASS_DESCRIPTIONS: Dict[str, str] = {
    "N": "Normal Beat",
    "S": "Supraventricular Ectopic Beat",
    "V": "Ventricular Ectopic Beat",
    "F": "Fusion Beat",
    "Q": "Unknown / Paced Beat",
}

# Standard AAMI EC57 mapping from MIT-BIH beat annotation symbols to 5 classes.
MITBIH_TO_AAMI: Dict[str, str] = {
    # Class N: Normal & bundle branch block / escape beats
    "N": "N",  # Normal beat
    "L": "N",  # Left bundle branch block beat
    "R": "N",  # Right bundle branch block beat
    "e": "N",  # Atrial escape beat
    "j": "N",  # Nodal (junctional) escape beat
    # Class S: Supraventricular ectopic beats
    "A": "S",  # Atrial premature beat
    "a": "S",  # Aberrated atrial premature beat
    "J": "S",  # Nodal (junctional) premature beat
    "S": "S",  # Supraventricular premature or ectopic beat
    # Class V: Ventricular ectopic beats
    "V": "V",  # Premature ventricular contraction
    "E": "V",  # Ventricular escape beat
    # Class F: Fusion beats
    "F": "F",  # Fusion of ventricular and normal beat
    # Class Q: Unknown, paced, and unclassifiable beats
    "/": "Q",  # Paced beat
    "f": "Q",  # Fusion of paced and normal beat
    "Q": "Q",  # Unclassifiable beat
}

# Project default paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"

MANUAL_DOWNLOAD_INSTRUCTIONS = """
Automatic download from PhysioNet failed.
To download the MIT-BIH Arrhythmia Database manually:
1. Visit https://physionet.org/content/mitdb/1.0.0/
2. Download the full dataset ZIP (or individual .dat, .hea, .atr files).
3. Extract all record files (100.dat, 100.hea, 100.atr, ..., 234.atr) directly into:
   {raw_dir}
4. Re-run this script to verify and process the dataset.
"""


def is_record_present(record_id: str, raw_dir: Path) -> bool:
    """Return True if header, signal (.dat), and annotation (.atr) files exist."""
    return all(
        (raw_dir / f"{record_id}.{ext}").is_file()
        for ext in ("hea", "dat", "atr")
    )


def download_mitbih(
    raw_dir: Path = DEFAULT_RAW_DIR,
    records: Optional[List[str]] = None,
    force: bool = False,
) -> Path:
    """
    Download MIT-BIH Arrhythmia Database files from PhysioNet into ``raw_dir``.

    Skips records that are already present on disk unless ``force=True``.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_records = records or MITBIH_RECORDS

    missing = [
        rec for rec in target_records
        if force or not is_record_present(rec, raw_dir)
    ]

    if not missing:
        logger.info("All %d MIT-BIH records already present in %s.", len(target_records), raw_dir)
        return raw_dir

    logger.info("Downloading %d MIT-BIH records to %s ...", len(missing), raw_dir)
    try:
        # Build explicit file list so only the needed .hea/.dat/.atr files are fetched.
        files_to_fetch = []
        for rec in missing:
            files_to_fetch.extend([f"{rec}.hea", f"{rec}.dat", f"{rec}.atr"])
        wfdb.dl_files(
            db="mitdb",
            dl_dir=str(raw_dir),
            files=files_to_fetch,
            keep_subdirs=False,
            overwrite=force,
        )
    except Exception as exc:
        logger.error("Failed to download MIT-BIH records: %s", exc)
        raise RuntimeError(
            MANUAL_DOWNLOAD_INSTRUCTIONS.format(raw_dir=raw_dir)
        ) from exc

    still_missing = [rec for rec in target_records if not is_record_present(rec, raw_dir)]
    if still_missing:
        raise RuntimeError(
            f"Incomplete download; missing records: {still_missing}.\n"
            + MANUAL_DOWNLOAD_INSTRUCTIONS.format(raw_dir=raw_dir)
        )

    logger.info("Successfully verified all %d MIT-BIH records.", len(target_records))
    return raw_dir


def map_annotation_to_aami(symbol: str) -> Optional[str]:
    """Map an MIT-BIH beat annotation symbol to an AAMI class or None if non-beat."""
    return MITBIH_TO_AAMI.get(symbol)


def _clean_invalid_samples(signal: np.ndarray) -> Tuple[np.ndarray, int]:
    """Replace NaN or Inf values via linear interpolation; return cleaned signal & count."""
    invalid_mask = ~np.isfinite(signal)
    n_invalid = int(np.sum(invalid_mask))
    if n_invalid == 0:
        return signal.astype(np.float64, copy=False), 0

    cleaned = signal.astype(np.float64, copy=True)
    valid_idx = np.flatnonzero(~invalid_mask)
    if len(valid_idx) == 0:
        raise ValueError("Signal contains only NaN/Inf values.")
    invalid_idx = np.flatnonzero(invalid_mask)
    cleaned[invalid_idx] = np.interp(invalid_idx, valid_idx, cleaned[valid_idx])
    return cleaned, n_invalid


def load_record(
    record_id: str,
    raw_dir: Path = DEFAULT_RAW_DIR,
    preferred_lead: str = "MLII",
) -> Dict[str, object]:
    """
    Load a single MIT-BIH record and its beat annotations.

    Prefers ``preferred_lead`` (typically MLII) and falls back to channel 0
    when that lead is unavailable (e.g., records 102 and 104).
    """
    raw_dir = Path(raw_dir)
    record_path = str(raw_dir / record_id)

    record = wfdb.rdrecord(record_path)
    annotation = wfdb.rdann(record_path, "atr")

    if record.p_signal is None or record.p_signal.size == 0:
        raise ValueError(f"Record {record_id} contains an empty signal array.")

    sig_names = list(record.sig_name or [])
    if preferred_lead in sig_names:
        lead_idx = sig_names.index(preferred_lead)
    else:
        lead_idx = 0

    lead_name = sig_names[lead_idx] if lead_idx < len(sig_names) else f"ch{lead_idx}"
    raw_signal = record.p_signal[:, lead_idx]
    cleaned_signal, n_invalid = _clean_invalid_samples(raw_signal)
    if n_invalid > 0:
        logger.warning("Record %s had %d invalid samples interpolated.", record_id, n_invalid)

    beat_samples: List[int] = []
    beat_symbols: List[str] = []
    beat_classes: List[str] = []
    for sample_idx, sym in zip(annotation.sample, annotation.symbol):
        aami_cls = map_annotation_to_aami(sym)
        if aami_cls is not None:
            beat_samples.append(int(sample_idx))
            beat_symbols.append(sym)
            beat_classes.append(aami_cls)

    return {
        "record_id": record_id,
        "signal": cleaned_signal,
        "fs": float(record.fs),
        "lead_name": lead_name,
        "all_leads": sig_names,
        "n_samples": int(len(cleaned_signal)),
        "duration_sec": float(len(cleaned_signal) / record.fs),
        "beat_samples": np.asarray(beat_samples, dtype=np.int64),
        "beat_symbols": beat_symbols,
        "beat_classes": beat_classes,
        "n_invalid_repaired": n_invalid,
    }


def summarize_dataset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    records: Optional[List[str]] = None,
) -> List[Dict[str, object]]:
    """Load metadata and per-class beat counts for all specified records."""
    target_records = records or MITBIH_RECORDS
    summaries: List[Dict[str, object]] = []
    for rec_id in target_records:
        data = load_record(rec_id, raw_dir=raw_dir)
        counts = {cls: 0 for cls in AAMI_CLASSES}
        for cls in data["beat_classes"]:
            counts[cls] += 1
        summaries.append({
            "record_id": rec_id,
            "lead_name": data["lead_name"],
            "fs": data["fs"],
            "n_samples": data["n_samples"],
            "duration_sec": data["duration_sec"],
            "total_beats": int(len(data["beat_samples"])),
            **counts,
        })
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify MIT-BIH dataset.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    download_mitbih(raw_dir=args.raw_dir, force=args.force)
    summaries = summarize_dataset(raw_dir=args.raw_dir)
    totals = {cls: sum(row[cls] for row in summaries) for cls in AAMI_CLASSES}
    total_beats = sum(totals.values())
    logger.info("Loaded %d records | Total AAMI beats: %d | Class totals: %s", len(summaries), total_beats, totals)


if __name__ == "__main__":
    main()
