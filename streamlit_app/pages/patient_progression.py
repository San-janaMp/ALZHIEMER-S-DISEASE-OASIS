# =============================================================================
# patient_progression.py — Patient Progression Analysis Page
# =============================================================================
# Visualises longitudinal changes across patient visits.
# =============================================================================

import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    CLINICAL_FEATURES, SYNTHETIC_DIR, DIAGNOSIS_COL,
    DATE_COL, PATIENT_ID_COL, VISIT_COL, VISIT_TO_MONTHS,
)


def _get_clinical_df() -> tuple[pd.DataFrame | None, str]:
    df = st.session_state.get("clinical_df")
    if df is not None and not df.empty:
        return df, "Uploaded / Active Session Data"

    local_csv = PROJECT_ROOT / "data" / "raw" / "clinical" / "oasis2_clinical.csv"
    if local_csv.exists():
        return pd.read_csv(local_csv), f"Local Clinical Data ({local_csv.name})"

    for fallback_csv in [
        PROJECT_ROOT / "data" / "synthetic_demo" / "synthetic_clinical.csv",
        PROJECT_ROOT / "synthetic_clinical.csv",
        SYNTHETIC_DIR / "clinical.csv",
    ]:
        if fallback_csv.exists():
            return pd.read_csv(fallback_csv), f"Fallback Demo ({fallback_csv.name})"
    return None, "None"


def _normalize_text(value: object) -> str:
    return str(value).strip().casefold()


def _visit_month_value(value: object) -> float:
    visit_code = _normalize_text(value)
    if visit_code in VISIT_TO_MONTHS:
        return float(VISIT_TO_MONTHS[visit_code])
    if visit_code in {"screen", "screening"}:
        return -1.0
    if visit_code.startswith("m") and visit_code[1:].isdigit():
        return float(visit_code[1:])
    return np.nan


def _months_from_baseline(patient_data: pd.DataFrame) -> np.ndarray | None:
    if len(patient_data) < 2:
        return None

    columns_by_name = {
        "".join(char for char in str(column).casefold() if char.isalnum()): column
        for column in patient_data.columns
    }
    for column_name, scale in (
        ("monthsfrombaseline", 1.0),
        ("monthfrombaseline", 1.0),
        ("monthssincebaseline", 1.0),
        ("yearsfrombaseline", 12.0),
        ("yearfrombaseline", 12.0),
        ("yearssincebaseline", 12.0),
    ):
        column = columns_by_name.get(column_name)
        if column is None:
            continue
        values = pd.to_numeric(patient_data[column], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        if np.isfinite(values).all() and np.unique(values).size == values.size:
            return values * scale

    if VISIT_COL in patient_data.columns:
        values = patient_data[VISIT_COL].map(_visit_month_value).to_numpy(dtype=float)
        if np.isfinite(values).all() and np.unique(values).size == values.size:
            return values

    if DATE_COL in patient_data.columns:
        dates = pd.to_datetime(patient_data[DATE_COL], errors="coerce")
        if dates.notna().all() and dates.nunique() == len(dates):
            return (
                (dates - dates.min()).dt.total_seconds()
                .to_numpy(dtype=float)
                / (30.4375 * 24 * 60 * 60)
            )

    return None


def _order_without_offsets(patient_data: pd.DataFrame) -> pd.DataFrame:
    if VISIT_COL in patient_data.columns:
        visit_order = patient_data[VISIT_COL].map(_visit_month_value)
        if visit_order.notna().any():
            ordered = patient_data.assign(_visit_order=visit_order)
            return ordered.sort_values("_visit_order", kind="stable").drop(
                columns="_visit_order"
            )

    if DATE_COL in patient_data.columns:
        dates = pd.to_datetime(patient_data[DATE_COL], errors="coerce")
        if dates.notna().any():
            ordered = patient_data.assign(_visit_order=dates)
            return ordered.sort_values("_visit_order", kind="stable").drop(
                columns="_visit_order"
            )

    return patient_data


def _padded_limits(values: np.ndarray, integer_axis: bool) -> tuple[float, float]:
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    span = maximum - minimum
    minimum_padding = 0.5 if integer_axis else max(0.5, abs(minimum) * 0.02)
    padding = max(minimum_padding, span * 0.12)
    return minimum - padding, maximum + padding


def render():
    """Render the Patient Progression page."""

    st.title("📈 Patient Progression Analysis")

    st.error(
        "⚠️ **DEMO DATA — NOT A REAL PATIENT OR CLINICAL PREDICTION.**"
    )

    st.markdown("---")

    df, source_label = _get_clinical_df()
    mri_volumes = st.session_state.get("mri_volumes", {})
    if df is None or PATIENT_ID_COL not in df.columns:
        st.warning("No clinical data found. Upload a CSV or add local clinical data.")
        return

    st.caption(
        f"Source: `{source_label}` | "
        f"3D MRI scans attached/in memory: `{len(mri_volumes)}`"
    )

    patient_labels = {}
    for value in df[PATIENT_ID_COL].dropna():
        patient_id = str(value).strip()
        if patient_id:
            patient_labels.setdefault(_normalize_text(patient_id), patient_id)
    patients = sorted(patient_labels.values(), key=str.casefold)
    if not patients:
        st.warning("No patient IDs found in the clinical data.")
        return

    dataset_signature = (
        source_label,
        tuple(str(column) for column in df.columns),
        df.shape,
        pd.util.hash_pandas_object(df, index=True).values.tobytes(),
    )
    preferred_patient = patient_labels.get("oas2_0001", patients[0])
    if st.session_state.get("pp_dataset_signature") != dataset_signature:
        st.session_state["pp_dataset_signature"] = dataset_signature
        st.session_state["pp_ptid"] = preferred_patient
    elif _normalize_text(st.session_state.get("pp_ptid", "")) not in patient_labels:
        st.session_state["pp_ptid"] = preferred_patient

    if st.button("Reset Selection / Reload Data", key="pp_reset_selection"):
        st.session_state["pp_ptid"] = preferred_patient

    selected_patient = st.selectbox(
        "Select Patient ID", patients, key="pp_ptid",
        help="Choose a patient to view their longitudinal progression.",
    )

    if selected_patient:
        normalized_patient = _normalize_text(selected_patient)
        patient_data = df[
            df[PATIENT_ID_COL].map(_normalize_text) == normalized_patient
        ].copy()

        months_from_baseline = _months_from_baseline(patient_data)
        if months_from_baseline is not None:
            patient_data = patient_data.assign(_trend_months=months_from_baseline)
            patient_data = patient_data.sort_values("_trend_months", kind="stable")
            x_values = patient_data["_trend_months"].to_numpy(dtype=float)
            x_tick_labels = None
            x_axis_label = "Months from Baseline"
        else:
            patient_data = _order_without_offsets(patient_data)
            x_values = np.arange(len(patient_data), dtype=float)
            x_tick_labels = [f"Visit {index}" for index in range(1, len(patient_data) + 1)]
            x_axis_label = "Visit (ordered; no usable dates or offsets)"

        st.subheader(f"Patient: {selected_patient}")

        normalized_mri_keys = {
            (_normalize_text(key[0]), _normalize_text(key[1]))
            for key in mri_volumes
            if isinstance(key, tuple) and len(key) == 2
        }
        matched_scans = 0
        if VISIT_COL in patient_data.columns:
            matched_scans = sum(
                (normalized_patient, _normalize_text(viscode)) in normalized_mri_keys
                for viscode in patient_data[VISIT_COL]
            )

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Number of Visits", len(patient_data))
            diagnoses = []
            if DIAGNOSIS_COL in patient_data.columns:
                diagnoses = (
                    patient_data[DIAGNOSIS_COL]
                    .astype("string")
                    .fillna("Unknown")
                    .str.strip()
                    .replace("", "Unknown")
                    .tolist()
                )
                st.markdown(f"**Diagnosis trajectory:** {' → '.join(diagnoses)}")
            else:
                st.markdown("**Diagnosis trajectory:** Not available")
        with col2:
            st.metric("3D MRI Scans Attached", f"{matched_scans} / {len(patient_data)}")
        with col3:
            normalized_diagnoses = [
                str(diagnosis).strip().upper() for diagnosis in diagnoses
            ]
            if not normalized_diagnoses:
                st.metric("Diagnosis", "Not available")
            elif normalized_diagnoses[0] != normalized_diagnoses[-1]:
                st.warning(f"⚠️ Diagnosis changed: {diagnoses[0]} → {diagnoses[-1]}")
            else:
                st.success(f"✅ Stable diagnosis: {diagnoses[0]}")

        # Clinical feature trajectories
        st.subheader("Clinical Feature Trajectories")

        available_features = [
            feature
            for feature in CLINICAL_FEATURES
            if feature in patient_data.columns
            and pd.to_numeric(patient_data[feature], errors="coerce").notna().any()
        ]

        if not available_features:
            st.info("No data for this patient.")
        else:
            selected_features = st.multiselect(
                "Select features to plot",
                available_features,
                default=available_features[:4] if len(available_features) >= 4 else available_features,
            )

            if selected_features:
                n_features = len(selected_features)
                cols_per_row = min(n_features, 2)
                rows = (n_features + cols_per_row - 1) // cols_per_row

                fig, axes = plt.subplots(
                    rows,
                    cols_per_row,
                    figsize=(7 * cols_per_row, 4.5 * rows),
                    dpi=160,
                    squeeze=False,
                    constrained_layout=True,
                )

                diagnoses_for_plot = None
                if DIAGNOSIS_COL in patient_data.columns:
                    diagnoses_for_plot = (
                        patient_data[DIAGNOSIS_COL]
                        .astype("string")
                        .fillna("Unknown")
                        .str.strip()
                        .str.upper()
                        .replace("", "Unknown")
                    )

                diagnosis_colors = {
                    "CN": "#2E8B57",
                    "MCI": "#E69500",
                    "AD": "#D64545",
                    "UNKNOWN": "#64748B",
                }

                for idx, feature in enumerate(selected_features):
                    row, col = divmod(idx, cols_per_row)
                    ax = axes[row][col]
                    values = pd.to_numeric(
                        patient_data[feature], errors="coerce"
                    ).to_numpy(dtype=float, na_value=np.nan)
                    valid_values = np.isfinite(values)
                    ax.plot(
                        x_values,
                        values,
                        color="#2563EB",
                        linewidth=1.8,
                        alpha=0.7,
                        zorder=1,
                    )

                    if diagnoses_for_plot is not None:
                        point_diagnoses = diagnoses_for_plot.to_numpy()
                        for stage in dict.fromkeys(point_diagnoses[valid_values]):
                            stage_mask = valid_values & (point_diagnoses == stage)
                            ax.scatter(
                                x_values[stage_mask],
                                values[stage_mask],
                                color=diagnosis_colors.get(stage, "#64748B"),
                                s=48,
                                edgecolors="white",
                                linewidths=0.8,
                                zorder=3,
                            )
                        legend_handles = [
                            Line2D(
                                [], [], color="#2563EB", linewidth=1.8,
                                label="Biomarker trend",
                            )
                        ] + [
                            Line2D(
                                [], [], marker="o", linestyle="",
                                markerfacecolor=diagnosis_colors.get(stage, "#64748B"),
                                markeredgecolor="white", markersize=7, label=stage,
                            )
                            for stage in dict.fromkeys(point_diagnoses[valid_values])
                        ]
                        legend_title = "Diagnosis stage"
                    else:
                        ax.scatter(
                            x_values[valid_values],
                            values[valid_values],
                            color="#2563EB",
                            s=48,
                            edgecolors="white",
                            linewidths=0.8,
                            zorder=3,
                        )
                        legend_handles = [
                            Line2D(
                                [], [], color="#2563EB", marker="o",
                                label="Measured value",
                            )
                        ]
                        legend_title = None

                    ax.set_xlabel(x_axis_label)
                    ax.set_ylabel(feature)
                    ax.set_title(feature, fontsize=11, fontweight="bold")
                    ax.yaxis.set_major_locator(
                        MaxNLocator(
                            nbins=6,
                            integer=feature.upper() in {"AGE", "MMSE"},
                        )
                    )
                    ax.set_ylim(
                        *_padded_limits(
                            values[valid_values],
                            integer_axis=feature.upper() in {"AGE", "MMSE"},
                        )
                    )
                    ax.grid(axis="y", color="#CBD5E1", linewidth=0.7, alpha=0.65)
                    ax.grid(axis="x", color="#E2E8F0", linewidth=0.5, alpha=0.45)
                    ax.tick_params(labelsize=8)
                    if x_tick_labels is None:
                        ax.margins(x=0.08)
                        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
                    else:
                        ax.set_xticks(x_values, x_tick_labels)
                        ax.set_xlim(-0.5, len(x_values) - 0.5)
                        ax.tick_params(axis="x", labelrotation=25)
                        for label in ax.get_xticklabels():
                            label.set_horizontalalignment("right")
                    ax.legend(
                        handles=legend_handles,
                        title=legend_title,
                        frameon=False,
                        fontsize=8,
                        title_fontsize=8,
                        loc="best",
                    )

                for idx in range(n_features, rows * cols_per_row):
                    row, col = divmod(idx, cols_per_row)
                    axes[row][col].set_visible(False)

                fig.suptitle(
                    f"Patient {selected_patient} — Longitudinal Trends",
                    fontsize=14,
                    fontweight="bold",
                )
                st.pyplot(fig, width="stretch")
                plt.close(fig)
            else:
                st.info("Select one or more metrics to display.")

        # Visit details table
        st.subheader("Visit Details")
        display_cols = [VISIT_COL, DIAGNOSIS_COL] + available_features
        display_cols = [c for c in display_cols if c in patient_data.columns]
        st.dataframe(
            patient_data[display_cols].reset_index(drop=True),
            width="stretch",
        )

    # Population-level progression
    st.markdown("---")
    st.subheader("🏥 Population-Level Progression")

    if DIAGNOSIS_COL not in df.columns:
        st.info("Diagnosis data is unavailable for the population-level summary.")
    else:
        mci_patients = df[
            df[DIAGNOSIS_COL].astype(str).str.strip().str.upper() == "MCI"
        ][PATIENT_ID_COL].dropna().unique()
        converters = []
        stable = []
        for pid in mci_patients:
            pdata = df[df[PATIENT_ID_COL].map(_normalize_text) == _normalize_text(pid)]
            diagnoses = pdata[DIAGNOSIS_COL].astype(str).str.strip().str.upper().unique()
            if "AD" in diagnoses:
                converters.append(pid)
            else:
                stable.append(pid)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total MCI Patients", len(mci_patients))
        with col2:
            st.metric("Converters (MCI→AD)", len(converters))
        with col3:
            rate = len(converters) / max(len(mci_patients), 1) * 100
            st.metric("Conversion Rate", f"{rate:.1f}%")
