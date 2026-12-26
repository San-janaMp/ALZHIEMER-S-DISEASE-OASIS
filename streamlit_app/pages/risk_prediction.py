import hashlib
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    CLASS_NAMES,
    CLINICAL_FEATURES,
    DATE_COL,
    DIAGNOSIS_COL,
    MAX_VISITS,
    MRI_TARGET_SIZE,
    PATIENT_ID_COL,
    PROCESSED_DIR,
    SYNTHETIC_DIR,
    VISIT_COL,
    VISIT_TO_MONTHS,
)
from data.clinical_preprocessing import clean_diagnosis, impute_missing
from data.mri_preprocessing import clip_intensity, normalize_volume, resize_volume
from models.full_model import AlzheimerModel
from streamlit_app.pages.upload_data import load_nifti_image, parse_mri_filename

FEATURE_ALIASES = {
    "AGE": ("AGE", "age"),
    "PTEDUCAT": ("PTEDUCAT", "education_years", "EDU"),
    "MMSE": ("MMSE", "mmse"),
    "APOE4": ("APOE4", "apoe4"),
    "CDRSB": ("CDRSB", "cdrsb"),
    "Hippocampus": ("Hippocampus", "hippocampus_volume"),
    "Ventricles": ("Ventricles", "ventricle_volume"),
    "WholeBrain": ("WholeBrain", "brain_volume"),
}


def _key_part(value: object) -> str:
    return str(value).strip().casefold()


def visit_sort_key(viscode: str) -> int:
    normalized = _key_part(viscode)
    month_lookup = {str(code).casefold(): month for code, month in VISIT_TO_MONTHS.items()}
    if normalized in month_lookup:
        return int(month_lookup[normalized])
    if normalized.startswith("m") and normalized[1:].isdigit():
        return int(normalized[1:])
    return 999


def _canonicalize_clinical_columns(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    column_lookup = {str(column).strip().casefold(): column for column in frame.columns}
    aliases = {
        PATIENT_ID_COL: ("PTID", "patient_id", "subject_id"),
        VISIT_COL: ("VISCODE", "visit", "visit_code"),
        DATE_COL: ("EXAMDATE", "exam_date"),
        DIAGNOSIS_COL: ("DX", "diagnosis"),
    }
    aliases.update(FEATURE_ALIASES)

    for canonical, choices in aliases.items():
        if canonical in frame.columns:
            continue
        match = next(
            (
                column_lookup[choice.strip().casefold()]
                for choice in choices
                if choice.strip().casefold() in column_lookup
            ),
            None,
        )
        if match is not None:
            frame.rename(columns={match: canonical}, inplace=True)

    required = [PATIENT_ID_COL, VISIT_COL, *CLINICAL_FEATURES]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            "Clinical data is missing model input columns: " + ", ".join(missing)
        )

    frame = frame.dropna(subset=[PATIENT_ID_COL, VISIT_COL]).drop_duplicates().copy()
    frame[PATIENT_ID_COL] = frame[PATIENT_ID_COL].astype(str).str.strip()
    frame[VISIT_COL] = frame[VISIT_COL].astype(str).str.strip().str.lower()

    if DIAGNOSIS_COL in frame.columns:
        frame[DIAGNOSIS_COL] = (
            frame[DIAGNOSIS_COL].astype("string").str.strip().str.upper()
        )
        frame = clean_diagnosis(frame)
        frame = impute_missing(frame)
    else:
        for feature in CLINICAL_FEATURES:
            frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
        if frame[CLINICAL_FEATURES].isna().any().any():
            raise ValueError(
                "Clinical values are missing and DX is unavailable for the "
                "training pipeline's diagnosis-group median imputation."
            )

    # AlzheimerDataset applies this final residual fill after group imputation.
    frame[CLINICAL_FEATURES] = (
        frame[CLINICAL_FEATURES]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
    )
    if frame.empty:
        raise ValueError("No usable clinical rows remain after training preprocessing.")
    return frame.reset_index(drop=True)


def _ordered_patient_rows(patient_df: pd.DataFrame) -> pd.DataFrame:
    ordered = patient_df.copy()
    if DATE_COL in ordered.columns:
        parsed_dates = pd.to_datetime(ordered[DATE_COL], errors="coerce")
        if parsed_dates.notna().any():
            ordered = ordered.assign(_sort_date=parsed_dates)
            return ordered.sort_values(
                "_sort_date", kind="stable", na_position="last"
            ).drop(columns="_sort_date").reset_index(drop=True)

    ordered = ordered.assign(
        _sort_month=ordered[VISIT_COL].map(visit_sort_key)
    )
    return ordered.sort_values(
        "_sort_month", kind="stable"
    ).drop(columns="_sort_month").reset_index(drop=True)


def _mri_directories(ptid: str) -> list[Path]:
    raw_directories = [
        PROJECT_ROOT / "data" / "raw" / "mri_nii_gz",
        PROJECT_ROOT / "data" / "raw" / "mri",
    ]
    if _key_part(ptid).startswith("synth"):
        return [
            SYNTHETIC_DIR / "mri_processed",
            PROCESSED_DIR / "mri",
            *raw_directories,
        ]
    return [
        PROCESSED_DIR / "mri",
        *raw_directories,
        SYNTHETIC_DIR / "mri_processed",
    ]


def _find_local_mri_source(ptid: str, viscode: str) -> tuple[Path, str] | None:
    expected_stem = f"{ptid}_{viscode}"
    normalized_stem = _key_part(expected_stem)
    for directory in _mri_directories(ptid):
        if not directory.is_dir():
            continue
        for suffix, kind in ((".pt", "tensor"), (".nii.gz", "dataset_nifti"), (".nii", "dataset_nifti")):
            direct = directory / f"{expected_stem}{suffix}"
            if direct.is_file():
                return direct, kind
        for path in directory.iterdir():
            if not path.is_file():
                continue
            for suffix, kind in (
                (".nii.gz", "dataset_nifti"),
                (".pt", "tensor"),
                (".nii", "dataset_nifti"),
            ):
                if path.name.casefold().endswith(suffix):
                    stem = path.name[: -len(suffix)]
                    if _key_part(stem) == normalized_stem:
                        return path, kind
    return None


def _validate_mri_tensor(tensor: torch.Tensor, source: str) -> torch.Tensor:
    tensor = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    expected_shape = (1, *MRI_TARGET_SIZE)
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"MRI tensor from {source} has shape {tuple(tensor.shape)}; "
            f"expected {expected_shape}."
        )
    if not torch.isfinite(tensor).all():
        raise ValueError(f"MRI tensor from {source} contains non-finite values.")
    return tensor


def _preprocess_uploaded_nifti(file_obj) -> torch.Tensor:
    image = nib.as_closest_canonical(load_nifti_image(file_obj))
    volume = np.asarray(image.get_fdata(dtype=np.float32))
    if volume.ndim == 4 and volume.shape[3] == 1:
        volume = volume[..., 0]
    if volume.ndim != 3:
        raise ValueError(
            f"Expected a 3D NIfTI volume (or a single-frame 4D volume), "
            f"got shape {volume.shape} for {file_obj.name}."
        )
    volume = clip_intensity(volume)
    volume = normalize_volume(volume)
    volume = resize_volume(volume)
    tensor = torch.from_numpy(volume).unsqueeze(0).to(dtype=torch.float32)
    return _validate_mri_tensor(tensor, file_obj.name)


def _preprocess_dataset_nifti(path: Path) -> torch.Tensor:
    image = nib.as_closest_canonical(nib.load(str(path)))
    volume = np.asarray(image.dataobj, dtype=np.float32)
    if volume.ndim == 4:
        volume = volume[..., 0]

    nonzero = volume[volume > 0]
    if nonzero.size > 0:
        volume = (volume - float(nonzero.mean())) / (float(nonzero.std()) + 1e-8)
    volume = np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0)
    tensor = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0)
    tensor = F.interpolate(
        tensor, size=MRI_TARGET_SIZE, mode="trilinear", align_corners=False
    )
    return _validate_mri_tensor(tensor.squeeze(0), str(path))


def _cached_mri_tensor(cache_key: tuple, loader: Callable[[], torch.Tensor]) -> torch.Tensor:
    cache = st.session_state.setdefault("rp_mri_input_cache", {})
    if cache_key not in cache:
        cache[cache_key] = loader()
    while len(cache) > 24:
        cache.pop(next(iter(cache)))
    return cache[cache_key]


def _uploaded_mri_map(raw_uploads: list) -> dict[tuple[str, str], object]:
    files_by_visit: dict[tuple[str, str], object] = {}
    for file_obj in raw_uploads:
        ptid, viscode = parse_mri_filename(file_obj.name)
        files_by_visit[(_key_part(ptid), _key_part(viscode))] = file_obj
    return files_by_visit


def _display_volume(tensor: torch.Tensor) -> np.ndarray:
    volume = tensor[0].numpy()
    minimum = float(volume.min())
    maximum = float(volume.max())
    if maximum - minimum < 1e-8:
        return np.zeros_like(volume, dtype=np.float32)
    return ((volume - minimum) / (maximum - minimum)).astype(np.float32)


def build_patient_tensors(
    patient_df: pd.DataFrame, raw_uploads: list
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[str],
    list[bool],
    pd.DataFrame,
    list[str],
    list[np.ndarray | None],
    tuple,
]:
    """Create training-aligned, padded MRI/clinical inputs for one patient."""
    ordered = _ordered_patient_rows(patient_df).head(MAX_VISITS).reset_index(drop=True)
    ptid = str(ordered[PATIENT_ID_COL].iloc[0]).strip()
    visits = ordered[VISIT_COL].astype(str).str.strip().tolist()
    upload_map = _uploaded_mri_map(raw_uploads)

    mri_seq = torch.zeros(
        (1, MAX_VISITS, 1, *MRI_TARGET_SIZE), dtype=torch.float32
    )
    clinical_rows = ordered[CLINICAL_FEATURES].to_numpy(dtype=np.float32)
    clinical_seq = torch.zeros(
        (1, MAX_VISITS, len(CLINICAL_FEATURES)), dtype=torch.float32
    )
    clinical_seq[0, : len(visits)] = torch.from_numpy(clinical_rows)
    visit_mask = torch.zeros((1, MAX_VISITS), dtype=torch.bool)
    has_mri: list[bool] = []
    sources: list[str] = []
    underlays: list[np.ndarray | None] = []
    source_signature: list[tuple | None] = []

    for visit_idx, viscode in enumerate(visits):
        normalized_key = (_key_part(ptid), _key_part(viscode))
        upload = upload_map.get(normalized_key)
        if upload is not None:
            file_id = getattr(upload, "file_id", None)
            upload_signature = (
                "upload",
                file_id if file_id is not None else id(upload),
                upload.name,
                getattr(upload, "size", None),
            )
            tensor = _cached_mri_tensor(
                upload_signature, lambda upload=upload: _preprocess_uploaded_nifti(upload)
            )
            source = f"Uploaded NIfTI: {upload.name} (training preprocessing)"
        else:
            local_source = _find_local_mri_source(ptid, viscode)
            if local_source is None:
                has_mri.append(False)
                sources.append("No training-aligned MRI found")
                underlays.append(None)
                source_signature.append(None)
                continue

            path, kind = local_source
            stat = path.stat()
            local_signature = (
                "local",
                str(path),
                stat.st_mtime_ns,
                stat.st_size,
            )
            if kind == "tensor":
                tensor = _cached_mri_tensor(
                    local_signature,
                    lambda path=path: _validate_mri_tensor(
                        torch.load(path, map_location="cpu", weights_only=True),
                        str(path),
                    ),
                )
                source = f"Training tensor: {path.relative_to(PROJECT_ROOT)}"
            else:
                tensor = _cached_mri_tensor(
                    local_signature,
                    lambda path=path: _preprocess_dataset_nifti(path),
                )
                source = f"Local NIfTI: {path.relative_to(PROJECT_ROOT)} (dataset preprocessing)"
            upload_signature = local_signature

        mri_seq[0, visit_idx] = tensor
        visit_mask[0, visit_idx] = True
        has_mri.append(True)
        sources.append(source)
        underlays.append(_display_volume(tensor))
        source_signature.append(upload_signature)

    return (
        mri_seq,
        clinical_seq,
        visit_mask,
        visits,
        has_mri,
        ordered,
        sources,
        underlays,
        tuple(source_signature),
    )


def _run_model_inference(
    model: AlzheimerModel,
    mri_seq: torch.Tensor,
    clinical_seq: torch.Tensor,
    visit_mask: torch.Tensor,
) -> tuple[np.ndarray, float]:
    if not bool(visit_mask.any()):
        raise ValueError("No training-aligned MRI visits are available for inference.")
    with torch.inference_mode():
        outputs = model(mri_seq, clinical_seq, mask=visit_mask)
    diagnosis_logits = outputs["diagnosis_logits"]
    progression_logits = outputs["progression_logits"]
    if diagnosis_logits.ndim != 3 or diagnosis_logits.shape[0] != 1:
        raise ValueError(
            f"Expected diagnosis logits shaped (1, T, C), got {tuple(diagnosis_logits.shape)}."
        )
    if diagnosis_logits.shape[1] != mri_seq.shape[1]:
        raise ValueError("Model diagnosis logits do not match the input visit sequence.")
    if diagnosis_logits.shape[2] != len(CLASS_NAMES):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} diagnostic classes, got {diagnosis_logits.shape[2]}."
        )
    if progression_logits.numel() != 1:
        raise ValueError(
            "The progression head must return one sequence-level logit per patient."
        )
    probabilities = torch.softmax(diagnosis_logits[0], dim=-1).cpu().numpy()
    progression_probability = float(
        torch.sigmoid(progression_logits.reshape(-1)[0]).cpu().item()
    )
    return probabilities, progression_probability


def _progression_status(predicted_stage: str, probability: float, has_mri: bool) -> str:
    if not has_mri:
        return "No aligned MRI"
    if predicted_stage == "MCI":
        return f"{probability * 100:.1f}% (sequence-level)"
    if predicted_stage == "CN":
        return "CN"
    return "AD"


def compute_3d_gradcam_and_attribution(
    model: AlzheimerModel,
    mri_seq: torch.Tensor,
    clinical_seq: torch.Tensor,
    visit_mask: torch.Tensor,
    visit_idx: int,
    target_class_idx: int,
    run_shap: bool = False,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Explain the selected visit using the same masked multimodal model inputs."""
    if not bool(visit_mask[0, visit_idx]):
        raise ValueError("Grad-CAM requires a training-aligned MRI for the selected visit.")

    model.eval()
    model.zero_grad(set_to_none=True)
    mri_input = mri_seq.detach()
    clinical_input = clinical_seq.detach().clone().requires_grad_(True)
    activations: list[torch.Tensor] = []
    last_conv = model.mri_encoder.conv_blocks[-1]

    def capture_last_conv(
        module: torch.nn.Module,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        if module is not last_conv or not inputs:
            raise RuntimeError("Unexpected MRI feature-map hook invocation.")
        output.retain_grad()
        activations.append(output)

    hook = last_conv.register_forward_hook(capture_last_conv)
    try:
        with torch.enable_grad():
            outputs = model(mri_input, clinical_input, mask=visit_mask)
            diagnosis_logits = outputs["diagnosis_logits"]
            fixed_mri_features = outputs["mri_features"].detach()
            score = diagnosis_logits[0, visit_idx, target_class_idx]
            score.backward(retain_graph=run_shap)
    finally:
        hook.remove()

    valid_visit_indices = torch.nonzero(visit_mask[0], as_tuple=False).flatten().tolist()
    activation_idx = valid_visit_indices.index(visit_idx)
    if activation_idx >= len(activations):
        raise RuntimeError("Could not capture the selected visit's MRI feature map.")
    activation = activations[activation_idx]
    if activation.grad is None:
        raise RuntimeError("Gradients were not captured for the selected MRI visit.")

    act = activation[0].detach()
    grad = activation.grad[0].detach()
    weights = grad.mean(dim=(1, 2, 3), keepdim=True)
    cam_small = torch.relu((weights * act).sum(dim=0))
    cam = F.interpolate(
        cam_small[None, None],
        size=MRI_TARGET_SIZE,
        mode="trilinear",
        align_corners=False,
    )[0, 0].cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    attribution = (
        clinical_input.grad[0, visit_idx] * clinical_input[0, visit_idx]
    ).detach().cpu().numpy()
    method = "Gradient × Input"

    if run_shap:
        import shap

        valid_clinical_rows = clinical_seq[0, visit_mask[0]].detach().cpu().numpy()
        target_values = clinical_seq[0, visit_idx].detach().cpu().numpy().reshape(1, -1)

        def predict_fn(feature_batch: np.ndarray) -> np.ndarray:
            sample_count = feature_batch.shape[0]
            clinical_batch = clinical_seq.repeat(sample_count, 1, 1)
            clinical_batch[:, visit_idx, :] = torch.as_tensor(
                feature_batch, dtype=clinical_seq.dtype, device=clinical_seq.device
            )
            mask_batch = visit_mask.repeat(sample_count, 1)
            with torch.inference_mode():
                mri_features_batch = fixed_mri_features.repeat(sample_count, 1, 1)
                clinical_features = model.clinical_encoder(clinical_batch)
                fused = model.cross_attention(
                    mri_features_batch, clinical_features, mask=mask_batch
                )
                temporal_features = model.temporal_transformer(
                    fused, mask=mask_batch
                )
                diagnosis_logits = model.diagnosis_head(temporal_features)
                probs = torch.softmax(
                    diagnosis_logits[:, visit_idx, :], dim=-1
                )
            return probs.cpu().numpy()

        explainer = shap.KernelExplainer(predict_fn, valid_clinical_rows)
        shap_values = explainer.shap_values(
            target_values, nsamples=64, silent=True
        )
        if isinstance(shap_values, list):
            attribution = np.asarray(shap_values[target_class_idx])[0]
        else:
            values = np.asarray(shap_values)
            if values.ndim == 3 and values.shape[-1] == len(CLASS_NAMES):
                attribution = values[0, :, target_class_idx]
            elif values.ndim == 3 and values.shape[1] == len(CLASS_NAMES):
                attribution = values[0, target_class_idx, :]
            elif values.ndim == 2 and values.shape[1] == len(CLINICAL_FEATURES):
                attribution = values[0]
            else:
                raise ValueError(
                    f"Unexpected SHAP output shape {values.shape}; cannot select "
                    f"class {CLASS_NAMES[target_class_idx]}."
                )
        method = "SHAP (local multimodal inputs)"

    return cam.astype(np.float32), attribution.astype(np.float32), method


def _orient_anatomical_slice_pair(
    background: np.ndarray, overlay: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if background.shape != overlay.shape:
        raise ValueError(
            f"MRI and Grad-CAM slices must have matching shapes; "
            f"got {background.shape} and {overlay.shape}."
        )
    return np.rot90(background, k=1), np.rot90(overlay, k=1)


def plot_gradcam_ortho(
    underlay: np.ndarray,
    heatmap: np.ndarray,
    axial_idx: int,
    coronal_idx: int,
    sagittal_idx: int,
):
    """Render Axial, Coronal, and Sagittal MRI slices overlaid with 3D Grad-CAM."""
    if underlay.ndim != 3 or heatmap.shape != underlay.shape:
        raise ValueError(
            f"MRI and Grad-CAM volumes must have the same 3D shape; "
            f"got {underlay.shape} and {heatmap.shape}."
        )
    x_size, y_size, z_size = underlay.shape
    if not (
        0 <= sagittal_idx < x_size
        and 0 <= coronal_idx < y_size
        and 0 <= axial_idx < z_size
    ):
        raise ValueError("Slice indices must match the MRI tensor's X, Y, and Z axes.")

    # RAS-oriented (X, Y, Z) planes use the same quarter-turn; origin="upper"
    # places the increasing anterior/superior axis at the top.
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4.2), facecolor="#0e1117", constrained_layout=True
    )
    slices = [
        (
            "Axial (anterior ↑)",
            underlay[:, :, axial_idx],
            heatmap[:, :, axial_idx],
        ),
        (
            "Coronal (superior ↑)",
            underlay[:, coronal_idx, :],
            heatmap[:, coronal_idx, :],
        ),
        (
            "Sagittal (anterior →)",
            underlay[sagittal_idx, :, :],
            heatmap[sagittal_idx, :, :],
        ),
    ]
    for axis, (title, background_slice, overlay_slice) in zip(axes, slices):
        background, overlay = _orient_anatomical_slice_pair(
            background_slice, overlay_slice
        )
        axis.imshow(background, cmap="gray", vmin=0.0, vmax=1.0, origin="upper")
        image = axis.imshow(
            overlay, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0, origin="upper"
        )
        axis.set_title(title, color="white", fontsize=11, fontweight="bold")
        axis.axis("off")

    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.82, pad=0.02)
    colorbar.set_label("3D Grad-CAM Saliency", color="white")
    colorbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(colorbar.ax.axes, "yticklabels"), color="white")
    return fig


@st.cache_resource
def load_alzheimer_model() -> tuple[AlzheimerModel, str | None]:
    """Load a complete local checkpoint; do not report predictions from random weights."""
    model = AlzheimerModel().to(torch.device("cpu"))
    candidate_paths = [
        PROJECT_ROOT / "checkpoints" / "best_model.pth",
        PROJECT_ROOT / "models_saved" / "best_model.pth",
    ]
    for folder in (PROJECT_ROOT / "checkpoints", PROJECT_ROOT / "models_saved"):
        if folder.is_dir():
            candidate_paths.extend(sorted(folder.glob("*.pth")))
            candidate_paths.extend(sorted(folder.glob("*.pt")))

    seen: set[Path] = set()
    for checkpoint_path in candidate_paths:
        if checkpoint_path in seen or not checkpoint_path.is_file():
            continue
        seen.add(checkpoint_path)
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )
        if not isinstance(state_dict, dict):
            raise TypeError(f"Checkpoint {checkpoint_path} has no model state dictionary.")
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model, str(checkpoint_path.relative_to(PROJECT_ROOT))

    model.eval()
    return model, None


def get_active_clinical_df() -> tuple[pd.DataFrame | None, str]:
    """Retrieve session clinical data or use a local demo CSV."""
    df = st.session_state.get("clinical_df")
    if df is not None and not df.empty:
        return df, "session_state (uploaded/local)"

    for fallback_csv in (
        PROJECT_ROOT / "data" / "synthetic_demo" / "synthetic_clinical.csv",
        PROJECT_ROOT / "synthetic_clinical.csv",
    ):
        if fallback_csv.is_file():
            return pd.read_csv(fallback_csv), str(
                fallback_csv.relative_to(PROJECT_ROOT)
            )
    return None, "none"


def _clinical_signature(patient_df: pd.DataFrame) -> str:
    columns = [
        PATIENT_ID_COL,
        VISIT_COL,
        *CLINICAL_FEATURES,
    ]
    if DIAGNOSIS_COL in patient_df.columns:
        columns.append(DIAGNOSIS_COL)
    if DATE_COL in patient_df.columns:
        columns.append(DATE_COL)
    row_hashes = pd.util.hash_pandas_object(
        patient_df[columns], index=True
    ).values.tobytes()
    return hashlib.sha256(row_hashes).hexdigest()


def render() -> None:
    st.warning("⚠️ DEMO DATA – NOT A REAL PATIENT OR CLINICAL PREDICTION.")
    st.title("Risk Prediction")
    st.subheader("3D Grad-CAM + SHAP Explainability")

    df, df_source = get_active_clinical_df()
    mri_volumes = st.session_state.get("mri_volumes", {})
    raw_uploads = st.session_state.get("mri_nifti_uploader") or []
    if not isinstance(raw_uploads, (list, tuple)):
        raw_uploads = [raw_uploads]
    if df is None:
        st.info(
            "No patient records found yet. Open **Upload Data** in the sidebar to load "
            "a clinical CSV and `.nii.gz` scans."
        )
        return

    try:
        prepared_df = _canonicalize_clinical_columns(df)
    except ValueError as error:
        st.error(str(error))
        return

    patient_ids = sorted(
        prepared_df[PATIENT_ID_COL].astype(str).str.strip().unique().tolist(),
        key=str.casefold,
    )
    if not patient_ids:
        st.info("No usable patient records are available.")
        return
    if st.session_state.get("rp_ptid") not in patient_ids:
        st.session_state["rp_ptid"] = patient_ids[0]

    model, checkpoint_path = load_alzheimer_model()
    checkpoint_label = checkpoint_path or "No compatible trained checkpoint found"
    st.caption(
        f"Data source: `{df_source}` | Checkpoint: `{checkpoint_label}` | "
        f"Cached upload MRI tensors: {len(mri_volumes)}"
    )
    if checkpoint_path is None:
        st.error(
            "Inference is unavailable until a trained local checkpoint is present; "
            "randomly initialized weights are not used."
        )
        return

    col_patient, col_visit, col_target = st.columns(3)
    with col_patient:
        selected_ptid = st.selectbox(
            "Select Patient (PTID)", patient_ids, key="rp_ptid"
        )

    patient_df = prepared_df[
        prepared_df[PATIENT_ID_COL].astype(str).str.strip().str.casefold()
        == _key_part(selected_ptid)
    ].copy()
    (
        mri_seq,
        clinical_seq,
        visit_mask,
        visits,
        has_mri,
        ordered_patient_df,
        mri_sources,
        underlays,
        mri_signature,
    ) = build_patient_tensors(patient_df, list(raw_uploads))

    aligned_visit_indices = [
        index for index, has_scan in enumerate(has_mri) if has_scan
    ]
    aligned_visits = [visits[index] for index in aligned_visit_indices]
    if len(patient_df) > MAX_VISITS:
        st.caption(
            f"Showing the first {MAX_VISITS} chronologically ordered visits "
            f"(model limit: {MAX_VISITS})."
        )

    if not aligned_visits:
        st.warning(
            "No training-aligned MRI scan is available for this patient's visits. "
            "Upload the original NIfTI or add the project's processed local MRI tensor."
        )
        empty_rows = []
        for index, visit in enumerate(visits):
            empty_rows.append(
                {
                    "Visit": visit,
                    "MRI": "Not available",
                    "P(CN)": "N/A",
                    "P(MCI)": "N/A",
                    "P(AD)": "N/A",
                    "Predicted Stage": "N/A",
                    "MCI → AD Status": "N/A (No aligned MRI)",
                }
            )
        st.subheader("Longitudinal Visit Probabilities (CN / MCI / AD)")
        st.dataframe(pd.DataFrame(empty_rows), width="stretch", hide_index=True)
        st.caption(
            f"Clinical features passed in training order: {', '.join(CLINICAL_FEATURES)}. "
            "The current checkpoint has no saved scaler; training uses unscaled "
            "clinical values with diagnosis-group median imputation, overall-median "
            "fallback, then residual zero-fill."
        )
        return

    if st.session_state.get("rp_visit") not in aligned_visits:
        st.session_state["rp_visit"] = aligned_visits[-1]
    with col_visit:
        selected_visit = st.selectbox(
            "Select Visit (MRI available)",
            options=aligned_visits,
            key="rp_visit",
        )
    visit_idx = visits.index(selected_visit)

    inference_key = (
        selected_ptid,
        _clinical_signature(ordered_patient_df),
        mri_signature,
        checkpoint_path,
    )
    inference_cache = st.session_state.setdefault("rp_inference_cache", {})
    if inference_key not in inference_cache:
        inference_cache[inference_key] = _run_model_inference(
            model, mri_seq, clinical_seq, visit_mask
        )
    while len(inference_cache) > 8:
        inference_cache.pop(next(iter(inference_cache)))
    diag_probs, progression_probability = inference_cache[inference_key]

    visit_probabilities = diag_probs[visit_idx]
    predicted_stage = CLASS_NAMES[int(np.argmax(visit_probabilities))]
    target_context = (selected_ptid, selected_visit)
    if st.session_state.get("_rp_target_context") != target_context:
        st.session_state["rp_target"] = predicted_stage
        st.session_state["_rp_target_context"] = target_context
    if st.session_state.get("rp_target") not in CLASS_NAMES:
        st.session_state["rp_target"] = predicted_stage
    with col_target:
        target_stage = st.selectbox(
            "Target Stage (Grad-CAM & SHAP)",
            options=CLASS_NAMES,
            key="rp_target",
        )
    target_class_idx = CLASS_NAMES.index(target_stage)

    mri_input_signature = (
        selected_ptid,
        selected_visit,
        mri_signature,
        _clinical_signature(ordered_patient_df),
        checkpoint_path,
    )
    attribution_cache = st.session_state.setdefault("rp_attribution_cache", {})
    shap_button_col, _ = st.columns([1, 3])
    with shap_button_col:
        compute_shap_now = st.button("Compute SHAP (CPU)", key="rp_shap_btn")
    explain_context = (mri_input_signature, visit_idx, target_class_idx)
    if st.session_state.get("_rp_shap_context") != explain_context:
        st.session_state["_rp_shap_context"] = None
    if compute_shap_now:
        st.session_state["_rp_shap_context"] = explain_context
    run_shap = st.session_state["_rp_shap_context"] == explain_context
    attribution_key = (
        mri_input_signature,
        visit_idx,
        target_class_idx,
        run_shap,
    )
    if attribution_key not in attribution_cache or (compute_shap_now and run_shap):
        attribution_cache[attribution_key] = compute_3d_gradcam_and_attribution(
            model,
            mri_seq,
            clinical_seq,
            visit_mask,
            visit_idx,
            target_class_idx,
            run_shap=run_shap,
        )
    while len(attribution_cache) > 12:
        attribution_cache.pop(next(iter(attribution_cache)))
    cam_3d, attribution_values, attribution_method = attribution_cache[attribution_key]

    ground_truth = (
        str(ordered_patient_df.iloc[visit_idx][DIAGNOSIS_COL])
        if DIAGNOSIS_COL in ordered_patient_df.columns
        else "N/A"
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        f"Predicted Stage ({selected_visit})",
        predicted_stage,
        f"{visit_probabilities.max() * 100:.1f}% confidence",
    )
    with m2:
        st.metric(
            "MCI → AD Risk",
            f"{progression_probability * 100:.1f}%",
            help=(
                "The progression head is sequence-level. Training excludes "
                "non-MCI progression targets (the progression loss is computed "
                "only for MCI patients)."
            ),
        )
    m3.metric("MRI Input", "Attached")
    m4.metric("Ground Truth", ground_truth)
    st.caption(
        f"MRI + Clinical | Selected input: {mri_sources[visit_idx]} | MRI tensor: "
        f"(1, {', '.join(str(size) for size in MRI_TARGET_SIZE)}); "
        "preprocessing matches the corresponding project training source. "
        f"Clinical order: "
        f"{', '.join(CLINICAL_FEATURES)}; training imputes by diagnosis-group "
        "median (overall median fallback), then fills residual missing values with "
        "0. This checkpoint contains no scaler statistics."
    )

    table_rows = []
    for index, visit in enumerate(visits):
        if has_mri[index]:
            probabilities = diag_probs[index]
            stage = CLASS_NAMES[int(np.argmax(probabilities))]
            probability_values = [
                f"{float(value) * 100:.1f}%" for value in probabilities
            ]
            progression_status = _progression_status(
                stage, progression_probability, has_mri[index]
            )
        else:
            stage = "N/A"
            probability_values = ["N/A", "N/A", "N/A"]
            progression_status = _progression_status(
                stage, progression_probability, has_mri[index]
            )
        table_rows.append(
            {
                "Visit": visit,
                "MRI": "Attached" if has_mri[index] else "Not available",
                "P(CN)": probability_values[0],
                "P(MCI)": probability_values[1],
                "P(AD)": probability_values[2],
                "Predicted Stage": stage,
                "MCI → AD Status": progression_status,
            }
        )

    st.subheader("Longitudinal Visit Probabilities (CN / MCI / AD)")
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)
    st.caption(
        "The progression head produces a patient-level sequence score, not an "
        "independent per-visit score; CN/AD rows are marked not applicable."
    )

    st.subheader(
        f"3D Grad-CAM Brain Saliency — {selected_ptid} "
        f"({selected_visit}) → {target_stage}"
    )
    underlay = underlays[visit_idx]
    if underlay is None:
        raise RuntimeError("Selected MRI visit has no display volume.")
    if underlay.shape != cam_3d.shape:
        raise RuntimeError(
            f"Selected MRI shape {underlay.shape} does not match "
            f"Grad-CAM shape {cam_3d.shape}."
        )
    slice_col1, slice_col2, slice_col3 = st.columns(3)
    axial_idx = slice_col1.slider(
        "Axial Slice (Z)",
        0,
        underlay.shape[2] - 1,
        underlay.shape[2] // 2,
        key="z_sl",
    )
    coronal_idx = slice_col2.slider(
        "Coronal Slice (Y)",
        0,
        underlay.shape[1] - 1,
        underlay.shape[1] // 2,
        key="y_sl",
    )
    sagittal_idx = slice_col3.slider(
        "Sagittal Slice (X)",
        0,
        underlay.shape[0] - 1,
        underlay.shape[0] // 2,
        key="x_sl",
    )
    fig_cam = plot_gradcam_ortho(
        underlay, cam_3d, axial_idx, coronal_idx, sagittal_idx
    )
    st.pyplot(fig_cam)
    plt.close(fig_cam)

    st.subheader(f"SHAP / Clinical Feature Attribution ({attribution_method})")
    attribution_df = pd.DataFrame(
        {"Feature": CLINICAL_FEATURES, "Attribution": attribution_values}
    ).sort_values("Attribution", key=np.abs, ascending=True)
    fig_shap, axis = plt.subplots(figsize=(8, 3.6), constrained_layout=True)
    colors = [
        "#d9534f" if value > 0 else "#337ab7"
        for value in attribution_df["Attribution"]
    ]
    axis.barh(attribution_df["Feature"], attribution_df["Attribution"], color=colors)
    axis.axvline(0.0, color="gray", linestyle="--", linewidth=0.9)
    axis.set_xlabel(f"Feature Attribution Toward {target_stage}")
    axis.set_title("Clinical Biomarker Importance")
    st.pyplot(fig_shap)
    plt.close(fig_shap)


show = render
main = render

if __name__ == "__main__":
    render()
