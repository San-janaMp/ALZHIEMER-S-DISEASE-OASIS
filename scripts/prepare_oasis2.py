import glob
from datetime import datetime, timedelta
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

OASIS_CLINICAL_DIR = Path("data/raw/oasis_clinical")
OASIS_MRI_DIR = Path("data/raw/oasis_MRI")
OUT_MRI_DIR = Path("data/raw/mri")
OUT_CLINICAL_DIR = Path("data/raw/clinical")

OUT_MRI_DIR.mkdir(parents=True, exist_ok=True)
OUT_CLINICAL_DIR.mkdir(parents=True, exist_ok=True)


def find_mri_candidates(mri_id: str) -> list[Path]:
    """Return all candidate 3D scan files for an OASIS-2 MRI ID, prioritizing .nii/.hdr."""
    patterns = [
        str(OASIS_MRI_DIR / "**" / mri_id / "RAW" / "*.nii*"),
        str(OASIS_MRI_DIR / "**" / mri_id / "RAW" / "*.hdr"),
        str(OASIS_MRI_DIR / "**" / mri_id / "RAW" / "*.img"),
        str(OASIS_MRI_DIR / "**" / mri_id / "**" / "*.hdr"),
        str(OASIS_MRI_DIR / "**" / mri_id / "**" / "*.img"),
    ]
    seen = set()
    candidates = []
    for pat in patterns:
        for match in sorted(glob.glob(pat, recursive=True)):
            p = Path(match)
            if p not in seen:
                seen.add(p)
                candidates.append(p)
    return candidates


def load_volume_safe(path: Path):
    """Try standard nib.load, then explicit Nifti1Pair / AnalyzeImage loaders."""
    for loader in (nib.load, nib.Nifti1Pair.from_filename, nib.AnalyzeImage.from_filename):
        try:
            img = loader(str(path))
            data = np.asarray(img.dataobj, dtype=np.float32)
            if data.ndim == 4 and data.shape[-1] == 1:
                data = data[..., 0]
            if data.ndim == 3 and data.size > 0:
                return data, img.affine
        except Exception:
            continue
    return None, None


def map_dx(row) -> str:
    cdr = row.get("CDR", np.nan)
    if pd.notna(cdr):
        cdr = float(cdr)
        if cdr == 0.0:
            return "CN"
        elif cdr == 0.5:
            return "MCI"
        else:
            return "AD"
    grp = str(row.get("Group", "")).strip().lower()
    if grp == "nondemented":
        return "CN"
    if grp == "converted":
        return "MCI"
    return "AD"


def main():
    csv_files = sorted(OASIS_CLINICAL_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {OASIS_CLINICAL_DIR}")

    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df = df.drop_duplicates(subset=["MRI ID"]).reset_index(drop=True)
    print(f"Loaded {len(df)} clinical rows from {[f.name for f in csv_files]}")

    base_date = datetime(2000, 1, 1)
    records = []
    missing_scans = 0

    for _, row in df.iterrows():
        ptid = str(row["Subject ID"]).strip()
        mri_id = str(row["MRI ID"]).strip()
        delay_days = int(row["MR Delay"]) if pd.notna(row.get("MR Delay")) else 0
        visit_num = int(row["Visit"]) if pd.notna(row.get("Visit")) else 1

        viscode = "bl" if (visit_num == 1 or delay_days == 0) else f"m{max(1, round(delay_days / 30))}"
        examdate = (base_date + timedelta(days=delay_days)).strftime("%Y-%m-%d")
        out_nii = OUT_MRI_DIR / f"{ptid}_{viscode}.nii.gz"

        if not out_nii.exists():
            loaded = False
            for cand in find_mri_candidates(mri_id):
                data, affine = load_volume_safe(cand)
                if data is not None:
                    nib.save(nib.Nifti1Image(data, affine), str(out_nii))
                    loaded = True
                    break
            if not loaded:
                missing_scans += 1
                continue

        etiv = row.get("eTIV", np.nan)
        nwbv = row.get("nWBV", np.nan)
        whole_brain = float(etiv) * float(nwbv) if (pd.notna(etiv) and pd.notna(nwbv)) else np.nan

        records.append({
            "PTID": ptid,
            "VISCODE": viscode,
            "EXAMDATE": examdate,
            "DX": map_dx(row),
            "AGE": row.get("Age", np.nan),
            "PTEDUCAT": row.get("EDUC", np.nan),
            "MMSE": row.get("MMSE", np.nan),
            "APOE4": np.nan,
            "CDRSB": row.get("CDR", np.nan),
            "Hippocampus": np.nan,
            "Ventricles": np.nan,
            "WholeBrain": whole_brain,
            "MRI_PATH": str(out_nii),
        })

    out_df = pd.DataFrame(records)
    out_csv = OUT_CLINICAL_DIR / "oasis2_clinical.csv"
    out_df.to_csv(out_csv, index=False)

    print(f"\nSaved {len(out_df)} aligned visits ({out_df['PTID'].nunique()} subjects) to {out_csv}")
    print(f"Skipped {missing_scans} rows with no readable MRI scan.")
    print("Diagnosis counts:\n", out_df["DX"].value_counts())


if __name__ == "__main__":
    main()
