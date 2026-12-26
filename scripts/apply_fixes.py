from pathlib import Path
import pandas as pd

# 1. Permanently use UTF-8 when writing evaluation_summary.txt
eval_path = Path("evaluation/evaluator.py")
eval_txt = eval_path.read_text(encoding="utf-8")
eval_txt = eval_txt.replace('open(summary_path, "w")', 'open(summary_path, "w", encoding="utf-8")')
eval_txt = eval_txt.replace("open(summary_path, 'w')", "open(summary_path, 'w', encoding='utf-8')")
eval_path.write_text(eval_txt, encoding="utf-8")
print("1. Updated UTF-8 encoding in evaluation/evaluator.py")

# 2. Guard plot_roc_curves in scripts/run_training.py
train_path = Path("scripts/run_training.py")
train_txt = train_path.read_text(encoding="utf-8")
target = "    evaluator.plot_roc_curves(results)"
replacement = (
    "    try:\n"
    "        evaluator.plot_roc_curves(results)\n"
    "    except Exception as e:\n"
    "        logger.warning('Skipping ROC plot due to split/class edge case: %s', e)"
)
if target in train_txt and "Skipping ROC plot" not in train_txt:
    train_txt = train_txt.replace(target, replacement)
    train_path.write_text(train_txt, encoding="utf-8")
    print("2. Guarded plot_roc_curves in scripts/run_training.py")
else:
    print("2. plot_roc_curves already guarded or not matched")

# 3. Fill all-NaN OASIS-2 columns with 0.0
csv_path = Path("data/processed/clinical_processed.csv")
df = pd.read_csv(csv_path)
for col in ["APOE4", "Hippocampus", "Ventricles"]:
    if col in df.columns and df[col].isna().all():
        df[col] = 0.0
df.to_csv(csv_path, index=False)
print("3. Filled all-NaN columns in data/processed/clinical_processed.csv")
