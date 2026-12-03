# -*- coding: utf-8 -*-
"""NCM sample statistics for NCM-Transfer_within_独立微调(1).py.
Read trusted local pickle only. No training, GPU, or model modification.
"""
from pathlib import Path
import argparse
import csv
import pickle
import random
import numpy as np

DATA_PATH = Path(r"your path")
LOADER_PATH = DATA_PATH / "NCM_loader-1.pkl"
OUTPUT_PATH = Path(__file__).resolve().parent
SPLIT_SEED = 2021
BATCH_SIZE = 1000
BATTERY_NAMES = ['CY25-05_1-#1',
 'CY25-05_1-#10',
 'CY25-05_1-#11',
 'CY25-05_1-#13',
 'CY25-05_1-#15',
 'CY25-05_1-#17',
 'CY25-05_1-#18',
 'CY25-05_1-#19',
 'CY25-05_1-#2',
 'CY25-05_1-#20',
 'CY25-05_1-#21',
 'CY25-05_1-#22',
 'CY25-05_1-#23',
 'CY25-05_1-#3',
 'CY25-05_1-#4',
 'CY25-05_1-#6',
 'CY25-05_1-#7',
 'CY25-05_1-#8',
 'CY25-05_1-#9',
 'CY35-05_1-#1',
 'CY35-05_1-#2',
 'CY35-05_1-#3',
 'CY35-05_1-#4',
 'CY45-05_1-#1',
 'CY45-05_1-#10',
 'CY45-05_1-#11',
 'CY45-05_1-#12',
 'CY45-05_1-#13',
 'CY45-05_1-#14',
 'CY45-05_1-#15',
 'CY45-05_1-#16',
 'CY45-05_1-#17',
 'CY45-05_1-#18',
 'CY45-05_1-#19',
 'CY45-05_1-#2',
 'CY45-05_1-#20',
 'CY45-05_1-#21',
 'CY45-05_1-#22',
 'CY45-05_1-#23',
 'CY45-05_1-#24',
 'CY45-05_1-#25',
 'CY45-05_1-#26',
 'CY45-05_1-#27',
 'CY45-05_1-#28',
 'CY45-05_1-#3',
 'CY45-05_1-#4',
 'CY45-05_1-#5',
 'CY45-05_1-#7',
 'CY45-05_1-#8',
 'CY45-05_1-#9']

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loader", type=Path, default=LOADER_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--in-stride", type=int, choices=[3, 10], default=None,
                        help="Specify actual cached window spacing only if known. Default: infer from label consistency.")
    return parser.parse_args()

def compatible(labels, gap):
    # If cached windows have row stride 1, capacity column k in row r
    # corresponds to column k-1 in row r+gap. Check all available pairs.
    # Equality is a consistency check, not proof of the cache provenance.
    if len(labels) <= gap:
        return None
    return bool(np.array_equal(labels[:-gap, 2:11], labels[gap:, 1:10]))

def label_ids(rows, positions, gap):
    # IDs within the retained observation sequence, not capacity values.
    return (rows[:, None] + np.asarray(positions)[None, :] * gap).ravel()

def main():
    args = parse_args()
    if not args.loader.is_file():
        raise FileNotFoundError(
            f"Actual training cache not found: {args.loader}. "
            "Use --loader only with the exact cache used in the reported experiment. "
            "The preprocessing script saves NCM_all_timestep.pkl under a different name; "
            "do not substitute it unless it is confirmed to contain the same data."
        )
    with args.loader.open("rb") as f:
        all_loader = pickle.load(f)
    # Exact list and split logic from the supplied training script.
    all_names = [name for name in BATTERY_NAMES if name in all_loader]
    if len(all_names) != 50:
        raise ValueError(f"Expected 50 designated cells, found {len(all_names)}.")
    random.Random(SPLIT_SEED).shuffle(all_names)
    splits = {"unused": all_names[:20], "val": all_names[20:25], "test": all_names[25:]}
    labels_by_cell = {}
    for name in all_names:
        entry = all_loader[name]
        labels = np.asarray(entry["lbl"])
        fea = entry["fea"]
        if labels.ndim != 2 or labels.shape[1] != 11:
            raise ValueError(f"{name}: unexpected label shape {labels.shape}")
        if len(fea) != len(labels):
            raise ValueError(f"{name}: feature/label count mismatch")
        if "cycle_life" not in entry:
            raise ValueError(f"{name}: missing cycle_life used by original training script")
        labels_by_cell[name] = labels

    checks = {}
    for gap in (3, 10):
        outcomes = [compatible(y, gap) for y in labels_by_cell.values()]
        checks[gap] = bool(any(v is True for v in outcomes) and not any(v is False for v in outcomes))
    candidates = [k for k, v in checks.items() if v]
    if args.in_stride is not None:
        if args.in_stride not in candidates:
            raise ValueError(f"Requested in_stride={args.in_stride} failed overlap consistency check: {checks}")
        gap = args.in_stride
    else:
        gap = candidates[0] if len(candidates) == 1 else None
    print("Cache:", args.loader)
    print("Window-spacing consistency checks:", checks)
    print("Inferred/confirmed in_stride:", gap if gap is not None else "Unknown")
    print("Assumed cached window row stride: 1 (as in supplied preprocessing).")
    print("Unique/overlap counts are conditional on the cached window construction.")
    print("Unused cells:", splits["unused"])
    print("Validation cells:", splits["val"])
    print("Fine-tuning/evaluation cells:", splits["test"])
    if gap is None:
        print("WARNING: Unique-label and overlap statistics unavailable; verify cache geometry.")

    detail = []
    unique_metrics = (
        "unique_validation_capacity_labels",
        "unique_fine_tuning_capacity_labels",
        "unique_evaluation_labels",
        "evaluation_targets_seen_in_same_ft_batch",
        "evaluation_targets_seen_in_any_ft_batch",
    )
    for split, names in splits.items():
        for name in names:
            y = labels_by_cell[name]
            saved = len(y)
            # No anomaly deletion or stride=10 in active NCM training code.
            # Both validation and test use stride=1 and discard the first row.
            rows = np.arange(saved, dtype=np.int64)[1:] if split != "unused" else np.arange(0, dtype=np.int64)
            n = len(rows)
            row = dict(
                split=split, cell=name, saved_windows=saved,
                removed_windows=0, cleaned_windows=saved,
                discarded_first_windows=int(split != "unused" and saved > 0),
                used_windows=n,
                pretraining_capacity_label_instances=0,
                unique_pretraining_capacity_labels=0,
                validation_capacity_label_instances=0,
                unique_validation_capacity_labels=0,
                fine_tuning_capacity_label_instances=0,
                unique_fine_tuning_capacity_labels=0,
                evaluation_label_instances=0, unique_evaluation_labels=0,
                fine_tuning_batches=0,
                evaluation_targets_seen_in_same_ft_batch=0,
                evaluation_targets_seen_in_any_ft_batch=0,
            )
            if split == "val":
                row["validation_capacity_label_instances"] = n  # valid_alpha: only position 10
                row["unique_validation_capacity_labels"] = n  # one distinct position per row if stride 1
            elif split == "test":
                row["fine_tuning_capacity_label_instances"] = 9 * n
                row["evaluation_label_instances"] = n
                row["unique_evaluation_labels"] = n
                row["fine_tuning_batches"] = (n + BATCH_SIZE - 1) // BATCH_SIZE
                if gap is not None:
                    ft = np.unique(label_ids(rows, np.arange(9), gap))
                    ev = label_ids(rows, [9], gap)
                    row["unique_fine_tuning_capacity_labels"] = len(ft)
                    row["evaluation_targets_seen_in_any_ft_batch"] = int(np.isin(ev, ft).sum())
                    for start in range(0, n, BATCH_SIZE):
                        rr = rows[start:start+BATCH_SIZE]
                        batch_ft = np.unique(label_ids(rr, np.arange(9), gap))
                        batch_ev = label_ids(rr, [9], gap)
                        row["evaluation_targets_seen_in_same_ft_batch"] += int(np.isin(batch_ev, batch_ft).sum())
                elif n:
                    for k in ("unique_fine_tuning_capacity_labels", "evaluation_targets_seen_in_same_ft_batch",
                              "evaluation_targets_seen_in_any_ft_batch"):
                        row[k] = None
            detail.append(row)

    metrics = [k for k in detail[0] if k not in ("split", "cell")]
    summary = []
    for split in ("unused", "val", "test", "total"):
        subset = [r for r in detail if split == "total" or r["split"] == split]
        result = dict(split=split, cells_in_saved_data=len(subset),
                      cells_with_used_windows=sum(r["used_windows"] > 0 for r in subset))
        for k in metrics:
            values = [r[k] for r in subset]
            result[k] = None if any(v is None for v in values) else sum(values)
        summary.append(result)
        print("\n" + "="*60 + "\n" + split.upper() + "\n" + "="*60)
        for k, v in result.items():
            if k != "split":
                print(f"{k}: {v:,}" if v is not None else f"{k}: N/A (cache geometry unknown)")

    args.output.mkdir(parents=True, exist_ok=True)
    for filename, records in (("NCM_statistics_summary.csv", summary), ("NCM_statistics_by_cell.csv", detail)):
        with (args.output / filename).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print("\nSaved two CSV files in:", args.output)
    print("Label counts are nominal positions, not multiplied by epochs or validation repetitions.")
    print("Fine-tuning overlap counts assume FineTrainer uses the supplied alpha masks.")
    print("No model or trainer was executed.")
    if len(all_loader) != len(all_names):
        print(f"Note: {len(all_loader)-len(all_names)} extra cache entries were not part of the designated list.")

if __name__ == "__main__":
    main()
