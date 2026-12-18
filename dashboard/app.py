"""
Interactive Streamlit Dashboard for ECG Arrhythmia Classification (1D CNN).

Run from project root:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_loader import (
    AAMI_CLASSES,
    AAMI_CLASS_DESCRIPTIONS,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    MITBIH_RECORDS,
    is_record_present,
    load_record,
)
from heartbeat_segmentation import (
    POST_R_SAMPLES,
    PRE_R_SAMPLES,
    SEGMENT_LENGTH,
    segment_single_signal,
)
from predict import DEFAULT_MODEL_PATH, ECGArrhythmiaPredictor
from preprocessing import (
    TARGET_FS,
    detect_r_peaks,
    preprocess_ecg_signal,
    remove_baseline_wander,
)

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
ARCH_DIR = PROJECT_ROOT / "architecture"

st.set_page_config(
    page_title="ECG Arrhythmia Classification | 1D CNN",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .disclaimer-box {
        background-color: #fff8e6;
        border-left: 5px solid #d97706;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        margin-bottom: 1rem;
        color: #78350f;
        font-size: 0.92rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem;
    }
    .pred-banner {
        background: linear-gradient(135deg, #eff6ff 0%, #f0fdf4 100%);
        border: 1px solid #bfdbfe;
        border-radius: 10px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_predictor() -> Optional[ECGArrhythmiaPredictor]:
    if not DEFAULT_MODEL_PATH.is_file():
        return None
    return ECGArrhythmiaPredictor(DEFAULT_MODEL_PATH)


@st.cache_data
def load_json_if_exists(path_str: str) -> Optional[dict]:
    path = Path(path_str)
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_disclaimer() -> None:
    st.markdown(
        '<div class="disclaimer-box">'
        "<strong>Educational &amp; Research Disclaimer:</strong> This application is an educational "
        "biomedical signal processing and deep learning project based on the MIT-BIH Arrhythmia Database. "
        "Outputs are model predictions for academic demonstration and must <strong>not</strong> be interpreted "
        "as confirmed clinical or medical diagnoses."
        "</div>",
        unsafe_allow_html=True,
    )


def parse_uploaded_csv(uploaded_file) -> Optional[np.ndarray]:
    """Parse 1D or multi-column CSV/TXT ECG upload into a 1D float64 array."""
    try:
        df = pd.read_csv(uploaded_file, header=None)
        # If first row contains non-numeric headers, re-read with header=0
        if not np.issubdtype(df.iloc[:, 0].dtype, np.number):
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            st.error("No numeric ECG columns found in the uploaded file.")
            return None
        if len(numeric_cols) > 1:
            col_choice = st.selectbox(
                "Select ECG signal column from uploaded file",
                options=numeric_cols,
            )
        else:
            col_choice = numeric_cols[0]
        return df[col_choice].to_numpy(dtype=np.float64)
    except Exception as exc:
        st.error(f"Could not parse uploaded ECG file: {exc}")
        return None


def page_home() -> None:
    st.title("🫀 ECG Arrhythmia Classification Using 1D CNN")
    st.caption("End-to-End Biomedical Signal Processing & Deep Learning System (MIT-BIH / AAMI EC57)")
    render_disclaimer()

    col1, col2, col3, col4 = st.columns(4)
    dataset_summary = load_json_if_exists(str(DEFAULT_PROCESSED_DIR / "dataset_summary.json"))
    eval_metrics = load_json_if_exists(str(RESULTS_DIR / "evaluation_metrics.json"))

    col1.metric("Dataset", "MIT-BIH", f"{dataset_summary['n_records']} records" if dataset_summary else "48 records")
    col2.metric(
        "Segmented Heartbeats",
        f"{dataset_summary['total_beats']:,}" if dataset_summary else "Pending",
        "256 samples @ 360 Hz",
    )
    col3.metric("AAMI Classes", "5 Categories", "N, S, V, F, Q")
    col4.metric(
        "Held-Out Test Accuracy",
        f"{eval_metrics['accuracy'] * 100:.2f}%" if eval_metrics else "Not Evaluated",
        f"Macro F1: {eval_metrics['macro_f1'] * 100:.2f}%" if eval_metrics else "",
    )

    st.markdown("---")
    left, right = st.columns([1.15, 1.0])
    with left:
        st.subheader("Project Introduction & Objectives")
        st.write(
            """
            Cardiac arrhythmias are irregular heartbeats caused by disturbances in the heart's electrical
            conduction system. Manual beat-by-beat inspection of long-term Holter electrocardiograms (ECGs)
            is time-consuming and prone to fatigue. This project implements an automated, reproducible
            **1D Convolutional Neural Network (1D CNN)** pipeline that filters raw ECG recordings,
            segments individual cardiac cycles around R-peaks, and classifies each heartbeat into the
            five AAMI-standard categories:
            """
        )
        st.markdown(
            """
            - **N — Normal Beat:** Normal sinus, bundle branch block (`L`, `R`), and escape beats (`e`, `j`)
            - **S — Supraventricular Ectopic Beat:** Premature atrial/junctional beats (`A`, `a`, `J`, `S`)
            - **V — Ventricular Ectopic Beat:** Premature ventricular contractions & ventricular escape (`V`, `E`)
            - **F — Fusion Beat:** Hybrid beat merging normal and ventricular depolarization (`F`)
            - **Q — Unknown / Paced Beat:** Paced (`/`), fusion-paced (`f`), and unclassifiable (`Q`) beats
            """
        )

        st.subheader("Technology Stack")
        tech_df = pd.DataFrame(
            [
                ("Deep Learning", "TensorFlow / Keras (1D CNN, BatchNorm, GAP, Adam)"),
                ("Biomedical Signal I/O", "WFDB (PhysioNet MIT-BIH records & annotations)"),
                ("Digital Signal Processing", "SciPy & NumPy (Butterworth IIR, Notch, Pan-Tompkins R-peak)"),
                ("Evaluation & Splitting", "Scikit-learn (Patient-wise splits, Precision/Recall/F1)"),
                ("Visualization & UI", "Matplotlib, Seaborn, Pandas, Streamlit"),
            ],
            columns=["Layer", "Technologies"],
        )
        st.table(tech_df)

    with right:
        st.subheader("System Architecture")
        sys_arch_path = ARCH_DIR / "system_architecture.png"
        if sys_arch_path.is_file():
            st.image(str(sys_arch_path), width="stretch")
        else:
            st.info("Run `python src/model.py` or `python src/train.py` to generate the architecture diagram.")


def page_signal_analysis() -> None:
    st.title("📈 ECG Signal Analysis & Preprocessing")
    render_disclaimer()

    available_records = [r for r in MITBIH_RECORDS if is_record_present(r, DEFAULT_RAW_DIR)]
    source_mode = st.radio(
        "Select ECG Signal Source",
        options=["MIT-BIH Local Record", "Upload CSV / TXT ECG Signal"],
        horizontal=True,
    )

    raw_sig: Optional[np.ndarray] = None
    fs: float = TARGET_FS
    ann_peaks: Optional[np.ndarray] = None
    title_label = "Uploaded ECG"

    if source_mode == "MIT-BIH Local Record":
        if not available_records:
            st.warning("No local MIT-BIH records found in `dataset/raw`. Run `python src/data_loader.py` first.")
            return
        c1, c2, c3 = st.columns(3)
        rec_id = c1.selectbox("MIT-BIH Record ID", options=available_records, index=0)
        start_sec = c2.number_input("Window Start (seconds)", min_value=0.0, max_value=1790.0, value=0.0, step=5.0)
        win_sec = c3.slider("Window Duration (seconds)", min_value=3, max_value=20, value=10)

        rec = load_record(rec_id, raw_dir=DEFAULT_RAW_DIR)
        fs = rec["fs"]
        s0 = int(start_sec * fs)
        s1 = min(len(rec["signal"]), s0 + int(win_sec * fs))
        raw_sig = rec["signal"][s0:s1]
        in_win = rec["beat_samples"][(rec["beat_samples"] >= s0) & (rec["beat_samples"] < s1)] - s0
        ann_peaks = in_win
        title_label = f"MIT-BIH Record {rec_id} ({rec['lead_name']}, {fs:.0f} Hz)"
    else:
        c1, c2 = st.columns([2, 1])
        uploaded = c1.file_uploader("Upload 1D ECG signal (.csv or .txt)", type=["csv", "txt"])
        fs = float(c2.number_input("Sampling Frequency (Hz)", min_value=50.0, max_value=2000.0, value=360.0, step=10.0))
        if uploaded is None:
            st.info("Upload a numeric CSV or TXT ECG signal to visualize preprocessing and R-peak segmentation.")
            return
        raw_sig = parse_uploaded_csv(uploaded)
        if raw_sig is None:
            return
        max_samples = int(20 * fs)
        if len(raw_sig) > max_samples:
            st.info(f"Displaying first 20 seconds ({max_samples} samples) of {len(raw_sig):,} total samples.")
            raw_sig = raw_sig[:max_samples]

    if raw_sig is None or len(raw_sig) < 64:
        st.error("Signal is too short for analysis (need at least 64 samples).")
        return

    baseline_corr = remove_baseline_wander(raw_sig, fs=fs)
    filtered = preprocess_ecg_signal(raw_sig, fs=fs, target_fs=TARGET_FS)
    detected_peaks = detect_r_peaks(filtered, fs=TARGET_FS)
    beats, valid_peaks, _ = segment_single_signal(filtered, detected_peaks, normalize=True)

    # Summary metrics
    est_hr = (60.0 * TARGET_FS / np.median(np.diff(detected_peaks))) if len(detected_peaks) >= 2 else 0.0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Signal Duration", f"{len(filtered) / TARGET_FS:.2f} s")
    m2.metric("Detected R-Peaks", f"{len(detected_peaks)}")
    m3.metric("Segmented Beats (256-pt)", f"{len(beats)}")
    m4.metric("Estimated Heart Rate", f"{est_hr:.1f} BPM" if est_hr > 0 else "N/A")

    # Plot 1: Raw vs Baseline-Corrected vs Filtered
    t_raw = np.arange(len(raw_sig)) / fs
    t_filt = np.arange(len(filtered)) / TARGET_FS
    fig, axes = plt.subplots(3, 1, figsize=(13, 7.5))
    axes[0].plot(t_raw, raw_sig, color="#d62728", linewidth=1.0)
    axes[0].set_title(f"{title_label} — Raw ECG Waveform", fontweight="bold")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(alpha=0.3)

    axes[1].plot(t_raw, baseline_corr, color="#ff7f0e", linewidth=1.0)
    axes[1].set_title("After Baseline Wander Removal (0.5 Hz High-Pass)", fontweight="bold")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(alpha=0.3)

    axes[2].plot(t_filt, filtered, color="#1f77b4", linewidth=1.1)
    axes[2].set_title("Final Preprocessed ECG (0.5 Hz HP + 60 Hz Notch + 40 Hz LP @ 360 Hz)", fontweight="bold")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_ylabel("Amplitude")
    axes[2].grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Plot 2: R-peaks on filtered ECG
    st.subheader("R-Peak Localization")
    fig_r, ax_r = plt.subplots(figsize=(13, 4.0))
    ax_r.plot(t_filt, filtered, color="#1f77b4", linewidth=1.1, label="Filtered ECG")
    if ann_peaks is not None and len(ann_peaks) > 0:
        scaled_ann = np.round(ann_peaks * (TARGET_FS / fs)).astype(np.int64)
        scaled_ann = scaled_ann[scaled_ann < len(filtered)]
        ax_r.scatter(
            scaled_ann / TARGET_FS,
            filtered[scaled_ann],
            color="#2ca02c",
            s=70,
            marker="o",
            label=f"PhysioNet Annotations ({len(scaled_ann)})",
            zorder=5,
        )
    if len(detected_peaks) > 0:
        ax_r.scatter(
            detected_peaks / TARGET_FS,
            filtered[detected_peaks],
            color="#d62728",
            s=55,
            marker="x",
            linewidths=2.0,
            label=f"Algorithmic R-Peaks ({len(detected_peaks)})",
            zorder=6,
        )
    ax_r.set_xlabel("Time (seconds)")
    ax_r.set_ylabel("Amplitude")
    ax_r.legend(loc="upper right")
    ax_r.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig_r)
    plt.close(fig_r)

    # Plot 3: Segmented Heartbeats
    st.subheader("Segmented & Normalized Heartbeats (256 Samples = 711 ms)")
    if len(beats) == 0:
        st.warning("No complete 256-sample heartbeat windows found in this window.")
    else:
        time_ms = (np.arange(SEGMENT_LENGTH) - PRE_R_SAMPLES) * (1000.0 / TARGET_FS)
        c_left, c_right = st.columns(2)
        with c_left:
            fig_ov, ax_ov = plt.subplots(figsize=(6.5, 4.0))
            for idx in range(min(len(beats), 20)):
                ax_ov.plot(time_ms, beats[idx], alpha=0.5, linewidth=1.0)
            ax_ov.axvline(0.0, color="black", linestyle="--", linewidth=1.0, label="R-Peak (0 ms)")
            ax_ov.set_title(f"Overlay of {min(len(beats), 20)} Normalized Beats")
            ax_ov.set_xlabel("Time relative to R-Peak (ms)")
            ax_ov.set_ylabel("Z-Score Amplitude")
            ax_ov.legend()
            ax_ov.grid(alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_ov)
            plt.close(fig_ov)

        with c_right:
            beat_idx = st.slider("Inspect Single Segmented Beat #", 0, len(beats) - 1, 0)
            fig_sb, ax_sb = plt.subplots(figsize=(6.5, 4.0))
            ax_sb.plot(time_ms, beats[beat_idx], color="#1f77b4", linewidth=1.8)
            ax_sb.axvline(0.0, color="#d62728", linestyle="--", linewidth=1.1, label=f"R-Peak @ sample {valid_peaks[beat_idx]}")
            ax_sb.set_title(f"Segmented Beat #{beat_idx} (Z-Score Normalized)")
            ax_sb.set_xlabel("Time relative to R-Peak (ms)")
            ax_sb.set_ylabel("Z-Score Amplitude")
            ax_sb.legend()
            ax_sb.grid(alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_sb)
            plt.close(fig_sb)


def page_classification() -> None:
    st.title("🔍 ECG Arrhythmia Classification (1D CNN Inference)")
    render_disclaimer()

    predictor = get_predictor()
    if predictor is None:
        st.error(
            f"Trained model not found at `{DEFAULT_MODEL_PATH}`. "
            "Run `python src/train.py` before running classification."
        )
        return

    splits = load_json_if_exists(str(DEFAULT_PROCESSED_DIR / "patient_splits.json"))
    test_records = splits["test"] if splits else [r for r in MITBIH_RECORDS if is_record_present(r, DEFAULT_RAW_DIR)]
    available_test = [r for r in test_records if is_record_present(r, DEFAULT_RAW_DIR)]

    input_mode = st.radio(
        "Choose Input Source for Classification",
        options=["Held-Out Test Patient Record (MIT-BIH)", "Upload ECG CSV / TXT"],
        horizontal=True,
    )

    beat_wave: Optional[np.ndarray] = None
    true_label: Optional[str] = None
    pred_result: Optional[dict] = None
    recording_summary: Optional[dict] = None

    if input_mode == "Held-Out Test Patient Record (MIT-BIH)":
        if not available_test:
            st.warning("No MIT-BIH records found locally. Download the dataset first.")
            return
        c1, c2 = st.columns(2)
        rec_id = c1.selectbox("Held-Out Test Patient Record", options=available_test)
        rec = load_record(rec_id, raw_dir=DEFAULT_RAW_DIR)
        filtered = preprocess_ecg_signal(rec["signal"], fs=rec["fs"], target_fs=TARGET_FS)
        beats, valid_peaks, kept_mask = segment_single_signal(filtered, rec["beat_samples"], normalize=True)
        kept_classes = [cls for cls, keep in zip(rec["beat_classes"], kept_mask) if keep]

        # Allow filtering by AAMI class so user can inspect N, S, V, F, Q easily
        present_classes = ["All"] + [c for c in AAMI_CLASSES if c in kept_classes]
        cls_filter = c2.selectbox("Filter Beats by Ground-Truth Class", options=present_classes)
        candidate_indices = [
            i for i, c in enumerate(kept_classes) if cls_filter == "All" or c == cls_filter
        ]
        sel_pos = st.slider(
            f"Select Heartbeat Index (matching count: {len(candidate_indices)})",
            min_value=0,
            max_value=max(0, len(candidate_indices) - 1),
            value=0,
        )
        chosen_idx = candidate_indices[sel_pos]
        beat_wave = beats[chosen_idx]
        true_label = kept_classes[chosen_idx]
        pred_result = predictor.predict_beat(
            beat_wave, fs=TARGET_FS, apply_preprocessing=False, already_normalized=True
        )
    else:
        c1, c2 = st.columns([2, 1])
        uploaded = c1.file_uploader("Upload single beat (<=512 samples) or continuous ECG (.csv/.txt)", type=["csv", "txt"])
        fs = float(c2.number_input("Sampling Rate (Hz)", min_value=50.0, max_value=2000.0, value=360.0, step=10.0))
        if uploaded is None:
            st.info("Upload a CSV/TXT ECG signal to run the 1D CNN classifier.")
            return
        sig = parse_uploaded_csv(uploaded)
        if sig is None:
            return
        if len(sig) <= SEGMENT_LENGTH * 2:
            pred_result = predictor.predict_beat(sig, fs=fs, apply_preprocessing=True)
            beat_wave = pred_result["processed_beat"]
        else:
            recording_summary = predictor.predict_recording(sig, fs=fs)
            if not recording_summary["predictions"]:
                st.warning("No valid heartbeats could be detected in the uploaded recording.")
                return
            beat_sel = st.slider(
                f"Detected {len(recording_summary['predictions'])} beats — Inspect Beat #",
                min_value=0,
                max_value=len(recording_summary["predictions"]) - 1,
                value=0,
            )
            beat_wave = recording_summary["beats"][beat_sel]
            pred_result = recording_summary["predictions"][beat_sel]

    if pred_result is not None and beat_wave is not None:
        pred_cls = pred_result["predicted_class"]
        conf_pct = pred_result["confidence"] * 100.0

        st.markdown(
            f"""
            <div class="pred-banner">
                <h3 style="margin:0;">Predicted Category: <code>{pred_cls}</code> — {pred_result['description']}</h3>
                <p style="margin:0.35rem 0 0 0; font-size:1.05rem;">
                    <strong>Model Confidence:</strong> {conf_pct:.2f}%
                    {f" &nbsp;|&nbsp; <strong>Ground-Truth MIT-BIH Label:</strong> <code>{true_label}</code> ({AAMI_CLASS_DESCRIPTIONS[true_label]})" if true_label else ""}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        left, right = st.columns([1.2, 1.0])
        with left:
            time_ms = (np.arange(len(beat_wave)) - PRE_R_SAMPLES) * (1000.0 / TARGET_FS)
            fig_w, ax_w = plt.subplots(figsize=(7.5, 4.2))
            ax_w.plot(time_ms, beat_wave, color="#1f77b4", linewidth=2.0, label="Normalized Input Beat")
            ax_w.axvline(0.0, color="#d62728", linestyle="--", linewidth=1.2, label="R-Peak Alignment")
            ax_w.set_title("Classified Heartbeat Waveform (256 Samples @ 360 Hz)", fontweight="bold")
            ax_w.set_xlabel("Time relative to R-Peak (ms)")
            ax_w.set_ylabel("Z-Score Amplitude")
            ax_w.legend(loc="upper right")
            ax_w.grid(alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_w)
            plt.close(fig_w)

        with right:
            probs = pred_result["probabilities"]
            prob_df = pd.DataFrame(
                [
                    {
                        "Class": c,
                        "Category": AAMI_CLASS_DESCRIPTIONS[c],
                        "Probability (%)": round(probs[c] * 100.0, 2),
                    }
                    for c in AAMI_CLASSES
                ]
            )
            fig_p, ax_p = plt.subplots(figsize=(6.0, 3.6))
            colors = ["#2ca02c" if c == pred_cls else "#64748b" for c in AAMI_CLASSES]
            bars = ax_p.barh(AAMI_CLASSES[::-1], [probs[c] * 100.0 for c in AAMI_CLASSES[::-1]], color=colors[::-1])
            ax_p.set_xlim(0, 108)
            ax_p.set_xlabel("Softmax Probability (%)")
            ax_p.set_title("Class Probability Distribution", fontweight="bold")
            ax_p.grid(axis="x", alpha=0.3)
            for bar in bars:
                w = bar.get_width()
                ax_p.text(w + 1.2, bar.get_y() + bar.get_height() / 2.0, f"{w:.2f}%", va="center", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig_p)
            plt.close(fig_p)
            st.dataframe(prob_df, width="stretch", hide_index=True)

        if recording_summary is not None:
            st.subheader("Full Recording Beat Summary")
            st.json(recording_summary["class_counts"])


def page_performance() -> None:
    st.title("📊 Model Performance (Held-Out Test Patients)")
    render_disclaimer()

    eval_metrics = load_json_if_exists(str(RESULTS_DIR / "evaluation_metrics.json"))
    train_meta = load_json_if_exists(str(MODELS_DIR / "training_metadata.json"))
    history = load_json_if_exists(str(MODELS_DIR / "training_history.json"))

    if not eval_metrics:
        st.warning("Evaluation metrics not found. Run `python src/train.py` and `python src/evaluate.py` first.")
        return

    st.info(
        f"**Zero-Leakage Held-Out Test Patients ({eval_metrics['n_test_records']} records):** "
        f"`{', '.join(eval_metrics['test_records'])}` — **{eval_metrics['n_test_beats']:,} heartbeats**"
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Overall Accuracy", f"{eval_metrics['accuracy'] * 100:.2f}%")
    m2.metric("Macro Precision", f"{eval_metrics['macro_precision'] * 100:.2f}%")
    m3.metric("Macro Recall", f"{eval_metrics['macro_recall'] * 100:.2f}%")
    m4.metric("Macro F1-Score", f"{eval_metrics['macro_f1'] * 100:.2f}%")
    m5.metric("Weighted F1-Score", f"{eval_metrics['weighted_f1'] * 100:.2f}%")

    st.markdown("---")
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Confusion Matrix")
        cm_img = RESULTS_DIR / "confusion_matrix.png"
        if cm_img.is_file():
            st.image(str(cm_img), width="stretch")
    with c_right:
        st.subheader("Per-Class Performance")
        pc_img = RESULTS_DIR / "graphs" / "08_per_class_performance.png"
        if pc_img.is_file():
            st.image(str(pc_img), width="stretch")

    st.subheader("Per-Class Metrics Table")
    per_cls_rows = []
    for cls in AAMI_CLASSES:
        row = eval_metrics["per_class"][cls]
        per_cls_rows.append(
            {
                "Class": cls,
                "Description": row["description"],
                "Precision (%)": round(row["precision"] * 100.0, 2),
                "Recall (%)": round(row["recall"] * 100.0, 2),
                "F1-Score (%)": round(row["f1_score"] * 100.0, 2),
                "Test Support (Beats)": row["support"],
            }
        )
    st.dataframe(pd.DataFrame(per_cls_rows), width="stretch", hide_index=True)

    if history:
        st.subheader("Training & Validation Accuracy and Loss Curves")
        hist_img = RESULTS_DIR / "graphs" / "07_training_history.png"
        if hist_img.is_file():
            st.image(str(hist_img), width="stretch")
        else:
            epochs = np.arange(1, len(history["loss"]) + 1)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
            ax1.plot(epochs, history["accuracy"], label="Train Acc")
            ax1.plot(epochs, history["val_accuracy"], label="Val Acc")
            ax1.set_title("Accuracy")
            ax1.legend()
            ax1.grid(alpha=0.3)
            ax2.plot(epochs, history["loss"], label="Train Loss")
            ax2.plot(epochs, history["val_loss"], label="Val Loss")
            ax2.set_title("Loss")
            ax2.legend()
            ax2.grid(alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)

    report_path = RESULTS_DIR / "classification_report.txt"
    if report_path.is_file():
        with st.expander("View Full Text Classification Report"):
            st.code(report_path.read_text(encoding="utf-8"), language="text")

    if train_meta:
        with st.expander("View Training Configuration & Patient Split Metadata"):
            st.json(train_meta)


def page_about() -> None:
    st.title("ℹ️ About the Project & Technical Architecture")
    render_disclaimer()

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.subheader("1. Why 1D Convolutional Neural Networks?")
        st.write(
            """
            An ECG beat is a 1D time-series voltage trace where diagnostic features—such as the P-wave,
            QRS complex duration/amplitude, ST-segment elevation, and T-wave inversion—are localized
            temporal shapes. A **1D CNN** slides learnable 1D filters (`k = 7, 5, 3`) across the 256-sample
            cardiac cycle to extract translation-invariant morphological features automatically:
            - **Conv1D:** Computes dot-products between learnable kernels and local ECG neighborhoods.
            - **Batch Normalization:** Normalizes intermediate feature maps to stabilize gradients and speed convergence.
            - **ReLU Activation:** `max(0, x)` introduces non-linearity while avoiding vanishing gradients.
            - **MaxPooling1D:** Halves temporal resolution (`256 -> 128 -> 64`) to build multi-scale receptive fields.
            - **Global Average Pooling (GAP):** Averages each feature channel over time, drastically reducing parameters and overfitting compared to flattening.
            - **Dropout + Dense + Softmax:** Regularizes the classifier and outputs calibrated probabilities over the 5 AAMI classes.
            """
        )

        st.subheader("2. ECG Signal Preprocessing Pipeline")
        st.markdown(
            """
            1. **0.5 Hz Zero-Phase High-Pass Filter:** Removes low-frequency baseline wander caused by respiration and electrode motion.
            2. **60 Hz Zero-Phase IIR Notch Filter:** Eliminates AC mains powerline interference present in clinical recordings.
            3. **40 Hz Zero-Phase Low-Pass Filter:** Attenuates high-frequency skeletal muscle (EMG) noise while preserving P-QRS-T morphology.
            4. **R-Peak Segmentation (`-90` to `+166` samples):** Captures 250 ms before and 461 ms after each R-peak (`256` samples @ `360 Hz`).
            5. **Per-Beat Z-Score Normalization:** Standardizes each heartbeat (`(x - μ) / σ`) so amplitude differences across patients do not bias the network.
            """
        )

        st.subheader("3. Patient-Wise Evaluation & Limitations")
        st.markdown(
            """
            - **Strict Patient-Wise Separation:** Beats from the same patient never appear in both training and test splits (records `201` and `202` from the same subject are grouped together), preventing optimistic data leakage.
            - **Class Imbalance:** Normal beats (`N`) vastly outnumber Fusion (`F`) and Supraventricular (`S`) beats; smoothed inverse-frequency class weights are used during training.
            - **Limitations:** Single-lead analysis (primarily MLII) without multi-beat rhythm/RR-interval context can limit separation of rhythm-dependent supraventricular (`S`) and fusion (`F`) beats. Not validated for clinical deployment.
            """
        )

    with c2:
        st.subheader("1D CNN Layer Architecture")
        cnn_img = ARCH_DIR / "cnn_architecture.png"
        if cnn_img.is_file():
            st.image(str(cnn_img), width="stretch")
        else:
            st.info("Run `python src/model.py` to generate `architecture/cnn_architecture.png`.")


def main() -> None:
    st.sidebar.title("Navigation")
    pages = {
        "HOME": page_home,
        "ECG SIGNAL ANALYSIS": page_signal_analysis,
        "ARRHYTHMIA CLASSIFICATION": page_classification,
        "MODEL PERFORMANCE": page_performance,
        "ABOUT PROJECT": page_about,
    }
    choice = st.sidebar.radio("Go to Page", options=list(pages.keys()))
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Final-Year E&TC Portfolio Project\n"
        "Dataset: PhysioNet MIT-BIH (360 Hz)\n"
        "Classes: AAMI EC57 (N, S, V, F, Q)"
    )
    pages[choice]()


if __name__ == "__main__":
    main()
