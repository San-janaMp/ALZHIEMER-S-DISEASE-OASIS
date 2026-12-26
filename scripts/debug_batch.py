import inspect
from pathlib import Path
import torch
import data.clinical_preprocessing as cp
import data.data_loader as dl

# 1. Show why training/metrics.py logged "No valid visits"
m_lines = Path("training/metrics.py").read_text(encoding="utf-8").splitlines()
for i, line in enumerate(m_lines):
    if "No valid visits" in line:
        print("=== training/metrics.py ===")
        for j in range(max(0, i - 10), min(len(m_lines), i + 5)):
            print(f"{j+1}: {m_lines[j]}")

# 2. Discover the actual preprocessing & dataloader functions
cp_funcs = [n for n, o in inspect.getmembers(cp, inspect.isfunction) if o.__module__ == cp.__name__]
dl_funcs = [n for n, o in inspect.getmembers(dl, inspect.isfunction) if o.__module__ == dl.__name__]
print("\ndata_loader funcs:", dl_funcs)

cp_fn = next(getattr(cp, n) for n in cp_funcs if "pipeline" in n or "preprocess" in n or "run" in n)
df = cp_fn(Path("data/processed/clinical_processed.csv"))

dl_fn = next(getattr(dl, n) for n in dl_funcs if "loader" in n or "build" in n or "get" in n or "create" in n)
print("Using:", dl_fn.__name__, inspect.signature(dl_fn))

mri_dir = Path("data/processed/mri")
sig = inspect.signature(dl_fn)
loaders = dl_fn(df, mri_dir=mri_dir) if "mri_dir" in sig.parameters else dl_fn(df, mri_dir)
train_loader = loaders[0] if isinstance(loaders, (tuple, list)) else loaders["train"]

batch = next(iter(train_loader))
print("\n=== First Train Batch ===")
for k, v in batch.items():
    if isinstance(v, torch.Tensor):
        has_nan = torch.isnan(v).any().item() if v.is_floating_point() else False
        print(f"  {k:18s} | shape={tuple(v.shape)} | dtype={v.dtype} | min={v.min().item():.4g} | max={v.max().item():.4g} | nan={has_nan}")
        if any(t in k for t in ("mask", "diag", "prog", "len", "visit", "label")):
            print(f"     values: {v.tolist()}")
    else:
        print(f"  {k:18s} | type={type(v).__name__} | val={v}")
