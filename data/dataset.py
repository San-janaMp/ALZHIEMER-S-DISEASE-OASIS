# =============================================================================
# dataset.py — PyTorch Dataset for Multimodal Longitudinal Alzheimer's Data
# =============================================================================
# Each sample represents ONE PATIENT across all their visits, with both
# MRI volumes and clinical features padded/masked to a fixed sequence length.
# MRI tensors are loaded lazily from disk for memory efficiency, with local
# fallbacks for .nii / .nii.gz and OASIS-2 raw .hdr + .img/.nifti pairs.
# =============================================================================

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from config.config import (
    CLINICAL_FEATURES,
    DATE_COL,
    DIAGNOSIS_COL,
    DIAGNOSIS_LABELS,
    MAX_VISITS,
    MRI_TARGET_SIZE,
    PATIENT_ID_COL,
    PROGRESSION_HORIZON_MONTHS,
    VISIT_COL,
    VISIT_TO_MONTHS,
)

logger = logging.getLogger(__name__)


class AlzheimerDataset(Dataset):
    """Multimodal longitudinal dataset for Alzheimer's Disease prediction.

    Each sample is **one patient** (not one visit), containing every visit's
    MRI tensor and clinical feature vector, padded to ``max_visits``.
    """

    def __init__(
        self,
        clinical_df: pd.DataFrame,
        mri_dir: str | Path,
        max_visits: int = MAX_VISITS,
        transform: Any | None = None,
        extra_mri_dirs: list[str | Path] | None = None,
        oasis_raw_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.mri_dir = Path(mri_dir)
        self.max_visits = max_visits
        self.transform = transform
        self.num_features = len(CLINICAL_FEATURES)

        project_root = Path(__file__).resolve().parent.parent
        self.extra_mri_dirs = [
            Path(p)
            for p in (
                extra_mri_dirs
                if extra_mri_dirs is not None
                else [
                    project_root / "data" / "raw" / "mri_nii_gz",
                    project_root / "data" / "raw" / "mri",
                ]
            )
        ]
        self.oasis_raw_dir = Path(
            oasis_raw_dir
            if oasis_raw_dir is not None
            else project_root / "data" / "raw" / "oasis_MRI"
        )
        self._hdr_index: dict[tuple[str, str], Path] | None = None

        self.patients: list[dict[str, Any]] = []
        self._prepare_patients(clinical_df)

        logger.info(
            "AlzheimerDataset initialised: %d patients, max_visits=%d",
            len(self.patients),
            self.max_visits,
        )

    def _sort_visits(self, group: pd.DataFrame) -> pd.DataFrame:
        """Sort a patient's visits chronologically."""
        if DATE_COL in group.columns:
            try:
                group = group.assign(
                    _sort_date=pd.to_datetime(group[DATE_COL], errors="coerce")
                )
                if group["_sort_date"].notna().any():
                    return group.sort_values("_sort_date").drop(columns=["_sort_date"])
            except Exception:  # noqa: BLE001
                pass

        group = group.assign(
            _sort_month=group[VISIT_COL].map(VISIT_TO_MONTHS).fillna(999)
        )
        return group.sort_values("_sort_month").drop(columns=["_sort_month"])

    def _compute_progression_label(self, visits: pd.DataFrame) -> int:
        """Determine MCI→AD progression label for a patient."""
        diagnoses = visits[DIAGNOSIS_COL].tolist()
        viscodes = visits[VISIT_COL].tolist()

        if len(diagnoses) == 0 or diagnoses[0] != "MCI":
            return -1

        for dx, vc in zip(diagnoses[1:], viscodes[1:]):
            months = VISIT_TO_MONTHS.get(vc, None)
            if dx == "AD":
                if months is not None and months <= PROGRESSION_HORIZON_MONTHS:
                    return 1
                if months is None:
                    return 1
        return 0

    def _prepare_patients(self, df: pd.DataFrame) -> None:
        """Group the DataFrame by patient and store metadata for lazy loading."""
        required_cols = {PATIENT_ID_COL, VISIT_COL, DIAGNOSIS_COL}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(
                f"Clinical DataFrame is missing required columns: {missing}"
            )

        for ptid, group in df.groupby(PATIENT_ID_COL):
            group = self._sort_visits(group.copy()).head(self.max_visits)
            num_visits = len(group)

            clinical_values = (
                group[CLINICAL_FEATURES]
                .apply(pd.to_numeric, errors="coerce")
                .fillna(0.0)
                .values.tolist()
            )
            diagnosis_values = [
                DIAGNOSIS_LABELS.get(dx, 0) for dx in group[DIAGNOSIS_COL].tolist()
            ]
            visit_codes = group[VISIT_COL].tolist()
            progression = self._compute_progression_label(group)

            self.patients.append(
                {
                    "ptid": str(ptid),
                    "num_visits": num_visits,
                    "visit_codes": visit_codes,
                    "clinical": clinical_values,
                    "diagnosis": diagnosis_values,
                    "progression": progression,
                }
            )

    def _build_hdr_index(self) -> dict[tuple[str, str], Path]:
        """Index OASIS-2 raw .hdr files by (PTID, MR_TAG) once."""
        index: dict[tuple[str, str], Path] = {}
        if not self.oasis_raw_dir.exists():
            return index

        pat = re.compile(r"^(OAS2_\d+)_(MR\d+)$", re.IGNORECASE)
        candidates: dict[tuple[str, str], list[Path]] = {}
        for hdr in self.oasis_raw_dir.rglob("*.hdr"):
            mr_dir = hdr.parent.parent if hdr.parent.name.upper() == "RAW" else hdr.parent
            match = pat.match(mr_dir.name)
            if not match:
                continue
            key = (match.group(1).upper(), match.group(2).upper())
            candidates.setdefault(key, []).append(hdr)

        for key, hdrs in candidates.items():
            hdrs.sort(key=lambda p: p.name)
            index[key] = hdrs[0]
        return index

    def _resolve_mri_source(self, ptid: str, viscode: str) -> tuple[Path | None, str]:
        """Resolve .pt, .nii/.nii.gz, or OASIS-2 .hdr pair for a visit."""
        pt_path = self.mri_dir / f"{ptid}_{viscode}.pt"
        if pt_path.is_file():
            return pt_path, "pt"

        for folder in [self.mri_dir, *self.extra_mri_dirs]:
            for ext in (".nii.gz", ".nii"):
                candidate = folder / f"{ptid}_{viscode}{ext}"
                if candidate.is_file():
                    return candidate, "nifti"

        if self._hdr_index is None:
            self._hdr_index = self._build_hdr_index()

        ptid_u = ptid.upper()
        vc_u = viscode.upper()
        if vc_u.startswith("MR"):
            hdr_path = self._hdr_index.get((ptid_u, vc_u))
            if hdr_path is not None:
                return hdr_path, "hdr"
        else:
            # Fallback: match MR1/MR2/MR3 by visit position if VISCODE is bl/m15/etc.
            for patient in self.patients:
                if patient["ptid"].upper() == ptid_u and viscode in patient["visit_codes"]:
                    idx = patient["visit_codes"].index(viscode) + 1
                    hdr_path = self._hdr_index.get((ptid_u, f"MR{idx}"))
                    if hdr_path is not None:
                        return hdr_path, "hdr"
                    break

        return None, "missing"

    def _load_volume_tensor(self, path: Path) -> torch.Tensor:
        """Load a NIfTI or Analyze/NIfTI-pair volume into (1, H, W, D) float32."""
        img = nib.as_closest_canonical(nib.load(str(path)))
        vol = np.asarray(img.dataobj, dtype=np.float32)
        if vol.ndim == 4:
            vol = vol[..., 0]

        nonzero = vol[vol > 0]
        if nonzero.size > 0:
            vol = (vol - float(nonzero.mean())) / (float(nonzero.std()) + 1e-8)
        vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)

        tensor = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)
        tensor = F.interpolate(
            tensor, size=MRI_TARGET_SIZE, mode="trilinear", align_corners=False
        )
        return tensor.squeeze(0).contiguous().float()

    def _load_mri(self, ptid: str, viscode: str) -> torch.Tensor:
        """Load a single MRI tensor from .pt, NIfTI, or raw OASIS-2 .hdr pair."""
        src_path, kind = self._resolve_mri_source(ptid, viscode)
        if src_path is not None:
            try:
                if kind == "pt":
                    tensor = torch.load(
                        src_path, map_location="cpu", weights_only=True
                    ).float()
                else:
                    tensor = self._load_volume_tensor(src_path)

                if self.transform is not None:
                    tensor = self.transform(tensor)
                return tensor.float()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to load MRI %s (%s): %s — using zero tensor",
                    src_path,
                    kind,
                    exc,
                )

        return torch.zeros(1, *MRI_TARGET_SIZE, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.patients)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        patient = self.patients[idx]
        ptid: str = patient["ptid"]
        num_visits: int = patient["num_visits"]

        mri_list: list[torch.Tensor] = []
        mri_valid: list[bool] = []

        for vc in patient["visit_codes"]:
            src_path, _ = self._resolve_mri_source(ptid, vc)
            mri_list.append(self._load_mri(ptid, vc))
            mri_valid.append(src_path is not None)

        pad_count = self.max_visits - num_visits
        zero_mri = torch.zeros(1, *MRI_TARGET_SIZE, dtype=torch.float32)
        for _ in range(pad_count):
            mri_list.append(zero_mri)
            mri_valid.append(False)

        mri_tensor_all = torch.stack(mri_list, dim=0)

        clinical_tensor = torch.zeros(
            self.max_visits, self.num_features, dtype=torch.float32
        )
        clinical_tensor[:num_visits] = torch.tensor(
            patient["clinical"], dtype=torch.float32
        )

        diagnosis_tensor = torch.zeros(self.max_visits, dtype=torch.long)
        diagnosis_tensor[:num_visits] = torch.tensor(
            patient["diagnosis"], dtype=torch.long
        )

        mask = torch.zeros(self.max_visits, dtype=torch.bool)
        for i in range(num_visits):
            mask[i] = mri_valid[i]

        progression = torch.tensor(patient["progression"], dtype=torch.long)

        return {
            "mri": mri_tensor_all,
            "clinical": clinical_tensor,
            "diagnosis": diagnosis_tensor,
            "progression": progression,
            "mask": mask,
            "patient_id": ptid,
            "num_visits": num_visits,
        }


def alzheimer_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Custom collate function for :class:`AlzheimerDataset`."""
    return {
        "mri": torch.stack([s["mri"] for s in batch], dim=0),
        "clinical": torch.stack([s["clinical"] for s in batch], dim=0),
        "diagnosis": torch.stack([s["diagnosis"] for s in batch], dim=0),
        "progression": torch.stack([s["progression"] for s in batch], dim=0),
        "mask": torch.stack([s["mask"] for s in batch], dim=0),
        "patient_id": [s["patient_id"] for s in batch],
        "num_visits": [s["num_visits"] for s in batch],
    }