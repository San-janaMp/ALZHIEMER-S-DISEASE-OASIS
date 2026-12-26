from pathlib import Path
import re
import nibabel as nib
import pandas as pd

roots = [
    Path("data/raw/oasis_MRI"),
    *Path.home().glob("Downloads/OAS2_RAW_PART*"),
]
dst = Path("data/raw/mri_nii_gz")
dst.mkdir(parents=True, exist_ok=True)

# Optional VISCODE mapping from your clinical CSV
vis_map = {}
for p in [Path("data/processed/clinical_processed.csv"), Path("data/raw/clinical/oasis2_clinical.csv")]:
    if p.exists():
        df = pd.read_csv(p)
        if {"PTID", "VISCODE"}.issubset(df.columns):
            for ptid, grp in df.groupby("PTID"):
                for idx, vc in enumerate(grp["VISCODE"].tolist(), start=1):
                    vis_map[(str(ptid), f"MR{idx}")] = str(vc)
        break

# Group .hdr files by (<PTID>, <MR#>) and pick lowest mpr index
groups = {}
pat = re.compile(r"^(OAS2_\d+)_(MR\d+)$", re.IGNORECASE)
for root in roots:
    if not root.exists():
        continue
    for hdr in root.rglob("*.hdr"):
        mr_dir = hdr.parent.parent if hdr.parent.name.upper() == "RAW" else hdr.parent
        m = pat.match(mr_dir.name)
        if not m:
            continue
        ptid, mr_tag = m.group(1).upper(), m.group(2).upper()
        key = (ptid, mr_tag)
        groups.setdefault(key, []).append(hdr)

converted = 0
for (ptid, mr_tag), hdrs in sorted(groups.items()):
    hdrs.sort(key=lambda p: p.name)
    chosen = hdrs[0]
    viscode = vis_map.get((ptid, mr_tag), mr_tag.lower())
    out_path = dst / f"{ptid}_{viscode}.nii.gz"
    if out_path.exists():
        continue
    try:
        img = nib.load(str(chosen))
        nib.save(img, str(out_path))
        converted += 1
    except Exception as exc:
        print(f"Skip {chosen}: {exc}")

print(f"Converted {converted} visit scans into {dst} (total .nii.gz: {len(list(dst.glob('*.nii.gz')))})")
