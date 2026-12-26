import gzip
import io
import tempfile
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

TARGET_SIZE = (96, 112, 96)


def uploaded_nifti_to_tensor(uploaded_file) -> torch.Tensor:
    """Convert an uploaded .nii or .nii.gz Streamlit file into (1, 96, 112, 96) float32 tensor."""
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()

    if name.endswith(".nii.gz"):
        raw_bytes = gzip.decompress(raw_bytes)

    suffix = ".nii"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        img = nib.load(str(tmp_path))
        img = nib.as_closest_canonical(img)  # Standardize orientation (RAS)
        vol = np.asarray(img.dataobj, dtype=np.float32)
    finally:
        tmp_path.unlink(missing_ok=True)

    if vol.ndim == 4:
        vol = vol[..., 0]

    nonzero = vol[vol > 0]
    if nonzero.size > 0:
        vol = (vol - float(nonzero.mean())) / (float(nonzero.std()) + 1e-8)
    vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)

    t = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W, D)
    t = F.interpolate(t, size=TARGET_SIZE, mode="trilinear", align_corners=False)
    return t.squeeze(0).contiguous().float()  # (1, 96, 112, 96)