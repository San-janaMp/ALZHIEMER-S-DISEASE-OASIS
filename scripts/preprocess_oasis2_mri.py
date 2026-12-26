from pathlib import Path
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

SRC_DIR = Path("data/raw/mri")
DST_DIR = Path("data/processed/mri")
TARGET_SIZE = (96, 112, 96)

DST_DIR.mkdir(parents=True, exist_ok=True)
nii_files = sorted(SRC_DIR.glob("*.nii.gz"))
print(f"Converting {len(nii_files)} NIfTI scans to {TARGET_SIZE} .pt tensors...")

for i, nii_path in enumerate(nii_files, 1):
    stem = nii_path.name.replace(".nii.gz", "")
    out_pt = DST_DIR / f"{stem}.pt"
    if out_pt.exists():
        continue

    img = nib.load(str(nii_path))
    vol = np.asarray(img.dataobj, dtype=np.float32)
    if vol.ndim == 4:
        vol = vol[..., 0]

    # Z-score normalize non-zero brain voxels
    nonzero = vol[vol > 0]
    if nonzero.size > 0:
        mean, std = float(nonzero.mean()), float(nonzero.std())
        vol = (vol - mean) / (std + 1e-8)
    vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)

    # Resize to (1, 96, 112, 96)
    t = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W, D)
    t = F.interpolate(t, size=TARGET_SIZE, mode="trilinear", align_corners=False)
    t = t.squeeze(0).contiguous().float()  # (1, 96, 112, 96)

    torch.save(t, out_pt)
    if i % 50 == 0 or i == len(nii_files):
        print(f"  Converted {i}/{len(nii_files)}")

print("Done! Total .pt files in data/processed/mri:", len(list(DST_DIR.glob("*.pt"))))
