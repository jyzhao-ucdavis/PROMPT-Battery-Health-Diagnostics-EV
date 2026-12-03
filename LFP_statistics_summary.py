# -*- coding: utf-8 -*-
"""LFP sample statistics only. Read trusted local pickle files; no model training."""
from pathlib import Path
import pickle
import csv
import numpy as np

# 与原始训练代码一致；如有需要，仅修改此路径
DATA_PATH = Path(r"your path")
OUTPUT_PATH = Path(__file__).resolve().parent
IGN_BAT = []  # 原代码仅在训练和验证阶段使用
N_CYC = 100
IN_STRIDE = 10
WINDOW_STRIDE = 1  # 原预处理保存窗口的步长
PRETRAIN_STRIDE = 10
TEST_STRIDE = 1
TEST_BATCH_SIZE = 2000
CAPACITY_OFFSETS = np.arange(0, N_CYC, IN_STRIDE)
FT_POSITIONS = np.arange(9)
EVAL_POSITION = 9

def load_obj(name):
    with (DATA_PATH / (name + ".pkl")).open("rb") as f:
        return pickle.load(f)

def label_ids(rows, positions):
    # 用同一电芯有效观测序号标识标签，避免按容量数值去重。
    # 原始预处理未保存原始循环号，但有效观测序号与保留循环一一对应。
    return (rows[:, None] * WINDOW_STRIDE
            + CAPACITY_OFFSETS[positions][None, :]).ravel()

def count_unique(rows, positions):
    return np.unique(label_ids(rows, positions)).size

detail = []
names_by_split = {}
for split in ("train", "val", "test"):
    data = load_obj("label_" + split)
    names_by_split[split] = set(data)
    for name, labels in data.items():
        labels = np.asarray(labels)
        if labels.ndim != 2 or labels.shape[1] != 11:
            raise ValueError(f"{split}/{name}: unexpected label shape {labels.shape}")
        # 完全复现原训练脚本：检查第1至10列（第0列为RUL）
        del_rows = []
        for i in range(1, 11):
            del_rows += list(np.where(np.abs(np.diff(labels[:, i])) > 0.05)[0])
        retained = np.delete(np.arange(len(labels)), del_rows)
        if split == "test":
            used = retained[::TEST_STRIDE][1:]
        else:
            used = retained[::PRETRAIN_STRIDE] if name not in IGN_BAT else retained[:0]

        row = dict(
            split=split, cell=name,
            saved_windows=len(labels),
            removed_windows=len(labels)-len(retained),
            cleaned_windows=len(retained),
            used_windows=len(used),
            pretraining_capacity_label_instances=0,
            unique_pretraining_capacity_labels=0,
            validation_capacity_label_instances=0,
            unique_validation_capacity_labels=0,
            fine_tuning_capacity_label_instances=0,
            unique_fine_tuning_capacity_labels=0,
            evaluation_label_instances=0,
            unique_evaluation_labels=0,
            fine_tuning_batches=0,
            evaluation_targets_seen_in_same_ft_batch=0,
            evaluation_targets_seen_in_any_ft_batch=0,
        )
        if split == "train":
            row["pretraining_capacity_label_instances"] = len(used)*10
            row["unique_pretraining_capacity_labels"] = count_unique(used, np.arange(10))
        elif split == "val":
            row["validation_capacity_label_instances"] = len(used)*10
            row["unique_validation_capacity_labels"] = count_unique(used, np.arange(10))
        else:
            ft_ids = np.unique(label_ids(used, FT_POSITIONS))
            eval_ids = label_ids(used, np.array([EVAL_POSITION]))
            row["fine_tuning_capacity_label_instances"] = len(used)*9
            row["unique_fine_tuning_capacity_labels"] = len(ft_ids)
            row["evaluation_label_instances"] = len(eval_ids)
            row["unique_evaluation_labels"] = len(np.unique(eval_ids))
            row["evaluation_targets_seen_in_any_ft_batch"] = int(
                np.isin(eval_ids, ft_ids).sum())
            for start in range(0, len(used), TEST_BATCH_SIZE):
                batch = used[start:start+TEST_BATCH_SIZE]
                batch_ft = np.unique(label_ids(batch, FT_POSITIONS))
                batch_eval = label_ids(batch, np.array([EVAL_POSITION]))
                row["fine_tuning_batches"] += 1
                row["evaluation_targets_seen_in_same_ft_batch"] += int(
                    np.isin(batch_eval, batch_ft).sum())
        detail.append(row)

for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    overlap = names_by_split[a] & names_by_split[b]
    if overlap:
        raise ValueError(f"Cell ID overlap between {a} and {b}: {sorted(overlap)}")

if not detail:
    raise ValueError("No cells in label dictionaries.")

metrics = [k for k in detail[0] if k not in ("split", "cell")]
summary = []
for split in ("train", "val", "test", "total"):
    subset = [r for r in detail if split == "total" or r["split"] == split]
    result = {
        "split": split,
        "cells_in_saved_data": len(subset),
        "cells_with_used_windows": sum(r["used_windows"] > 0 for r in subset),
    }
    result.update({k: sum(r[k] for r in subset) for k in metrics})
    summary.append(result)
    print("\n" + "="*60 + "\n" + split.upper() + "\n" + "="*60)
    for k, v in result.items():
        if k != "split":
            print(f"{k}: {v:,}")

def save_csv(filename, rows):
    with (OUTPUT_PATH / filename).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

save_csv("LFP_statistics_summary.csv", summary)
save_csv("LFP_statistics_by_cell.csv", detail)
print("\nSaved two CSV files in:", OUTPUT_PATH)
print("Note: label counts are nominal positions, not multiplied by epochs.")
print("Note: validation counts assume the pretraining alpha applies to validation.")
print("Note: fine-tuning counts use the supplied script's 9 nonzero weights.")
print("Note: no actual model or trainer execution was performed.")
