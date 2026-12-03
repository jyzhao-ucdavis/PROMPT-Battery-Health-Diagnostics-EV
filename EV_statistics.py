# -*- coding: utf-8 -*-
"""EV fleet statistics, using the exact lists in the supplied 70% training script.
Reads trusted local PKL files only. Does not execute training or change weights.
Counts are nominal data positions, not repeated epoch exposures.
"""
import argparse
import csv
import pickle
from pathlib import Path
import numpy as np

LOADER_PATH = Path(r"your path")
OUTPUT_PATH = Path(__file__).resolve().parent
BATCH_SIZE = 1000
# Original supplied script has ifTransfer=True and nonzero first 9 train weights.
# --no-fine-tuning describes an alternative run with ifTransfer=False, not the supplied run.
SPLITS = {'train': ['vin105_filtered_segments_final_final',
           'vin127_filtered_segments_final_final',
           'vin166_filtered_segments_final_final',
           'vin178_filtered_segments_final_final',
           'vin184_filtered_segments_final_final',
           'vin186_filtered_segments_final_final',
           'vin209_filtered_segments_final_final',
           'vin220_filtered_segments_final_final',
           'vin226_filtered_segments_final_final',
           'vin232_filtered_segments_final_final',
           'vin242_filtered_segments_final_final',
           'vin269_filtered_segments_final_final',
           'vin275_filtered_segments_final_final',
           'vin276_filtered_segments_final_final',
           'vin293_filtered_segments_final_final',
           'vin128_filtered_segments_final_final',
           'vin134_filtered_segments_final_final',
           'vin142_filtered_segments_final_final',
           'vin144_filtered_segments_final_final',
           'vin145_filtered_segments_final_final',
           'vin188_filtered_segments_final_final',
           'vin146_filtered_segments_final_final',
           'vin147_filtered_segments_final_final',
           'vin149_filtered_segments_final_final',
           'vin14_filtered_segments_final_final',
           'vin150_filtered_segments_final_final',
           'vin151_filtered_segments_final_final',
           'vin152_filtered_segments_final_final',
           'vin153_filtered_segments_final_final',
           'vin155_filtered_segments_final_final',
           'vin160_filtered_segments_final_final',
           'vin163_filtered_segments_final_final',
           'vin169_filtered_segments_final_final',
           'vin170_filtered_segments_final_final',
           'vin172_filtered_segments_final_final',
           'vin174_filtered_segments_final_final',
           'vin176_filtered_segments_final_final',
           'vin177_filtered_segments_final_final',
           'vin179_filtered_segments_final_final',
           'vin182_filtered_segments_final_final',
           'vin183_filtered_segments_final_final',
           'vin185_filtered_segments_final_final',
           'vin189_filtered_segments_final_final',
           'vin190_filtered_segments_final_final',
           'vin191_filtered_segments_final_final',
           'vin192_filtered_segments_final_final',
           'vin193_filtered_segments_final_final',
           'vin194_filtered_segments_final_final',
           'vin195_filtered_segments_final_final',
           'vin196_filtered_segments_final_final',
           'vin197_filtered_segments_final_final',
           'vin199_filtered_segments_final_final',
           'vin19_filtered_segments_final_final',
           'vin1_filtered_segments_final_final',
           'vin200_filtered_segments_final_final',
           'vin201_filtered_segments_final_final',
           'vin180_filtered_segments_final_final',
           'vin203_filtered_segments_final_final',
           'vin204_filtered_segments_final_final',
           'vin205_filtered_segments_final_final',
           'vin206_filtered_segments_final_final',
           'vin17_filtered_segments_final_final',
           'vin39_filtered_segments_final_final',
           'vin211_filtered_segments_final_final',
           'vin212_filtered_segments_final_final',
           'vin213_filtered_segments_final_final',
           'vin216_filtered_segments_final_final',
           'vin218_filtered_segments_final_final',
           'vin91_filtered_segments_final_final',
           'vin219_filtered_segments_final_final',
           'vin8_filtered_segments_final_final',
           'vin89_filtered_segments_final_final',
           'vin221_filtered_segments_final_final',
           'vin222_filtered_segments_final_final',
           'vin223_filtered_segments_final_final',
           'vin224_filtered_segments_final_final',
           'vin228_filtered_segments_final_final',
           'vin229_filtered_segments_final_final',
           'vin230_filtered_segments_final_final',
           'vin231_filtered_segments_final_final',
           'vin234_filtered_segments_final_final',
           'vin94_filtered_segments_final_final',
           'vin97_filtered_segments_final_final',
           'vin235_filtered_segments_final_final',
           'vin236_filtered_segments_final_final',
           'vin12_filtered_segments_final_final',
           'vin239_filtered_segments_final_final',
           'vin23_filtered_segments_final_final',
           'vin87_filtered_segments_final_final',
           'vin240_filtered_segments_final_final',
           'vin244_filtered_segments_final_final',
           'vin83_filtered_segments_final_final',
           'vin248_filtered_segments_final_final',
           'vin249_filtered_segments_final_final',
           'vin24_filtered_segments_final_final',
           'vin250_filtered_segments_final_final',
           'vin251_filtered_segments_final_final',
           'vin254_filtered_segments_final_final',
           'vin82_filtered_segments_final_final',
           'vin202_filtered_segments_final_final',
           'vin259_filtered_segments_final_final',
           'vin25_filtered_segments_final_final',
           'vin258_filtered_segments_final_final',
           'vin260_filtered_segments_final_final',
           'vin263_filtered_segments_final_final',
           'vin85_filtered_segments_final_final',
           'vin264_filtered_segments_final_final',
           'vin265_filtered_segments_final_final',
           'vin81_filtered_segments_final_final',
           'vin267_filtered_segments_final_final',
           'vin268_filtered_segments_final_final',
           'vin80_filtered_segments_final_final',
           'vin26_filtered_segments_final_final',
           'vin270_filtered_segments_final_final',
           'vin271_filtered_segments_final_final',
           'vin273_filtered_segments_final_final',
           'vin274_filtered_segments_final_final',
           'vin278_filtered_segments_final_final',
           'vin88_filtered_segments_final_final',
           'vin77_filtered_segments_final_final',
           'vin279_filtered_segments_final_final',
           'vin281_filtered_segments_final_final',
           'vin283_filtered_segments_final_final',
           'vin284_filtered_segments_final_final',
           'vin86_filtered_segments_final_final',
           'vin76_filtered_segments_final_final',
           'vin287_filtered_segments_final_final',
           'vin289_filtered_segments_final_final',
           'vin75_filtered_segments_final_final',
           'vin28_filtered_segments_final_final',
           'vin290_filtered_segments_final_final',
           'vin291_filtered_segments_final_final',
           'vin292_filtered_segments_final_final',
           'vin294_filtered_segments_final_final',
           'vin74_filtered_segments_final_final',
           'vin295_filtered_segments_final_final',
           'vin296_filtered_segments_final_final',
           'vin297_filtered_segments_final_final',
           'vin299_filtered_segments_final_final',
           'vin29_filtered_segments_final_final',
           'vin300_filtered_segments_final_final',
           'vin30_filtered_segments_final_final',
           'vin71_filtered_segments_final_final',
           'vin32_filtered_segments_final_final',
           'vin33_filtered_segments_final_final',
           'vin62_filtered_segments_final_final',
           'vin36_filtered_segments_final_final',
           'vin90_filtered_segments_final_final',
           'vin73_filtered_segments_final_final',
           'vin38_filtered_segments_final_final',
           'vin3_filtered_segments_final_final',
           'vin257_filtered_segments_final_final',
           'vin40_filtered_segments_final_final',
           'vin42_filtered_segments_final_final',
           'vin6_filtered_segments_final_final',
           'vin43_filtered_segments_final_final',
           'vin44_filtered_segments_final_final',
           'vin49_filtered_segments_final_final',
           'vin21_filtered_segments_final_final',
           'vin72_filtered_segments_final_final',
           'vin57_filtered_segments_final_final',
           'vin59_filtered_segments_final_final',
           'vin69_filtered_segments_final_final',
           'vin60_filtered_segments_final_final',
           'vin61_filtered_segments_final_final',
           'vin67_filtered_segments_final_final',
           'vin64_filtered_segments_final_final',
           'vin66_filtered_segments_final_final'],
 'val': ['vin101_filtered_segments_final_final',
         'vin102_filtered_segments_final_final',
         'vin103_filtered_segments_final_final',
         'vin104_filtered_segments_final_final',
         'vin106_filtered_segments_final_final',
         'vin99_filtered_segments_final_final',
         'vin108_filtered_segments_final_final',
         'vin10_filtered_segments_final_final',
         'vin114_filtered_segments_final_final',
         'vin115_filtered_segments_final_final',
         'vin117_filtered_segments_final_final',
         'vin118_filtered_segments_final_final',
         'vin122_filtered_segments_final_final',
         'vin124_filtered_segments_final_final',
         'vin125_filtered_segments_final_final',
         'vin35_filtered_segments_final_final',
         'vin98_filtered_segments_final_final',
         'vin92_filtered_segments_final_final',
         'vin7_filtered_segments_final_final',
         'vin68_filtered_segments_final_final',
         'vin4_filtered_segments_final_final',
         'vin63_filtered_segments_final_final',
         'vin5_filtered_segments_final_final',
         'vin52_filtered_segments_final_final',
         'vin41_filtered_segments_final_final'],
 'test': ['vin238_filtered_segments_final_final',
          'vin100_filtered_segments_final_final',
          'vin16_filtered_segments_final_final',
          'vin34_filtered_segments_final_final',
          'vin215_filtered_segments_final_final',
          'vin37_filtered_segments_final_final',
          'vin262_filtered_segments_final_final',
          'vin272_filtered_segments_final_final',
          'vin116_filtered_segments_final_final',
          'vin45_filtered_segments_final_final',
          'vin138_filtered_segments_final_final',
          'vin285_filtered_segments_final_final',
          'vin288_filtered_segments_final_final',
          'vin159_filtered_segments_final_final',
          'vin11_filtered_segments_final_final',
          'vin266_filtered_segments_final_final',
          'vin79_filtered_segments_final_final',
          'vin55_filtered_segments_final_final',
          'vin255_filtered_segments_final_final',
          'vin286_filtered_segments_final_final',
          'vin84_filtered_segments_final_final',
          'vin15_filtered_segments_final_final',
          'vin171_filtered_segments_final_final',
          'vin56_filtered_segments_final_final',
          'vin54_filtered_segments_final_final',
          'vin173_filtered_segments_final_final',
          'vin120_filtered_segments_final_final',
          'vin47_filtered_segments_final_final',
          'vin253_filtered_segments_final_final',
          'vin298_filtered_segments_final_final',
          'vin20_filtered_segments_final_final',
          'vin140_filtered_segments_final_final',
          'vin130_filtered_segments_final_final',
          'vin208_filtered_segments_final_final',
          'vin31_filtered_segments_final_final',
          'vin112_filtered_segments_final_final',
          'vin119_filtered_segments_final_final',
          'vin121_filtered_segments_final_final',
          'vin237_filtered_segments_final_final',
          'vin168_filtered_segments_final_final',
          'vin132_filtered_segments_final_final',
          'vin139_filtered_segments_final_final',
          'vin141_filtered_segments_final_final',
          'vin95_filtered_segments_final_final',
          'vin143_filtered_segments_final_final',
          'vin148_filtered_segments_final_final',
          'vin157_filtered_segments_final_final',
          'vin167_filtered_segments_final_final']}


def load_pickle(path):
    with path.open("rb") as f:
        return pickle.load(f)


def compatible(y, gap):
    # Conditional on consecutive cached rows being unit-stride windows.
    if len(y) <= gap:
        return None
    return bool(np.array_equal(y[:-gap, 2:11], y[gap:, 1:10]))


def ids(rows, positions, gap):
    return (rows[:, None] + np.asarray(positions)[None, :] * gap).ravel()


def write_csv(path, data):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loader", type=Path, default=LOADER_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--results", type=Path, default=None,
                        help="Optional exact saved result PKL (e.g. shiche-70%%.1.pkl). Checks IDs and SOH lengths.")
    parser.add_argument("--no-fine-tuning", action="store_true",
                        help="Only use for a confirmed run with ifTransfer=False.")
    parser.add_argument("--in-stride", type=int, choices=[1,3,10], default=None,
                        help="Known cache sampling interval; requires label consistency. Default: infer conditionally.")
    args = parser.parse_args()
    if not args.loader.is_file():
        raise FileNotFoundError(f"Training cache not found: {args.loader}")
    data = load_pickle(args.loader)
    names = [name for group in SPLITS.values() for name in group]
    if len(set(names)) != 241:
        raise ValueError("Original split contains duplicate vehicle IDs")
    missing = [name for name in names if name not in data]
    if missing:
        raise KeyError(f"Missing designated vehicles: {missing}")
    labels = {}
    for name in names:
        d = data[name]
        y = np.asarray(d["lbl"])
        if y.ndim != 2 or y.shape[1] != 11:
            raise ValueError(f"{name}: expected [N,11] labels, found {y.shape}")
        if len(d["fea"]) != len(y):
            raise ValueError(f"{name}: feature/label count mismatch")
        if "cycle_life" not in d:
            raise KeyError(f"{name}: missing cycle_life")
        labels[name] = y
    checks = {}
    for g in (1,3,10):
        outcomes = [compatible(y, g) for y in labels.values()]
        checks[g] = any(v is True for v in outcomes) and not any(v is False for v in outcomes)
    candidates = [g for g, ok in checks.items() if ok]
    if args.in_stride is not None and args.in_stride not in candidates:
        raise ValueError(f"Requested in_stride failed consistency check: {checks}")
    gap = args.in_stride if args.in_stride is not None else (candidates[0] if len(candidates)==1 else None)
    print("Cache:", args.loader)
    print("Training / validation / test vehicles:", *(len(SPLITS[s]) for s in ("train","val","test")))
    print("Fine-tuning enabled for counted protocol:", not args.no_fine_tuning)
    print("Conditional window spacing checks:", checks, "Selected:", gap)
    print("Unique/overlap counts assume cached windows have consecutive start positions (row stride 1).")
    print("The actual preprocessing script was not supplied; this assumption is not verified by equal labels alone.")
    detail=[]
    for split, group in SPLITS.items():
        for name in group:
            y = labels[name]
            saved = len(y)
            # Training and validation use all cached rows. Test drops the first row.
            rows = np.arange(saved, dtype=np.int64)[1:] if split=="test" else np.arange(saved, dtype=np.int64)
            n = len(rows)
            ft = split=="test" and not args.no_fine_tuning
            # Original code skips scalar RUL results (normally one test window).
            # If no test windows remain, original np.vstack on empty predictions can fail.
            eval_n = n if split=="test" and n>1 else 0
            row = dict(split=split, vehicle=name, saved_windows=saved,
                removed_windows=0, cleaned_windows=saved,
                discarded_first_windows=int(split=="test" and saved>0), used_windows=n,
                fleet_training_capacity_label_instances=10*n if split=="train" else 0,
                unique_fleet_training_capacity_labels=0,
                validation_capacity_label_instances=10*n if split=="val" else 0,
                unique_validation_capacity_labels=0,
                fine_tuning_capacity_label_instances=9*n if ft else 0,
                unique_fine_tuning_capacity_labels=0,
                evaluation_label_instances=eval_n,
                unique_evaluation_labels=eval_n,
                inference_windows_before_result_skip=n if split=="test" else 0,
                fine_tuning_batches=(n+BATCH_SIZE-1)//BATCH_SIZE if ft else 0,
                evaluation_targets_seen_in_same_ft_batch=0,
                evaluation_targets_seen_in_any_ft_batch=0,
                skipped_evaluation_vehicle=int(split=="test" and n<=1))
            if split in ("train","val"):
                key = "unique_fleet_training_capacity_labels" if split=="train" else "unique_validation_capacity_labels"
                row[key] = len(np.unique(ids(rows, np.arange(10), gap))) if gap is not None else (None if n else 0)
            if ft and n:
                if gap is None:
                    row["unique_fine_tuning_capacity_labels"] = None
                    if eval_n:
                        row["evaluation_targets_seen_in_same_ft_batch"] = None
                        row["evaluation_targets_seen_in_any_ft_batch"] = None
                else:
                    supervised = np.unique(ids(rows, np.arange(9), gap))
                    row["unique_fine_tuning_capacity_labels"] = len(supervised)
                    if eval_n:
                        row["evaluation_targets_seen_in_any_ft_batch"] = int(np.isin(ids(rows,[9],gap),supervised).sum())
                        for start in range(0,n,BATCH_SIZE):
                            rr=rows[start:start+BATCH_SIZE]
                            sup=np.unique(ids(rr,np.arange(9),gap))
                            row["evaluation_targets_seen_in_same_ft_batch"] += int(np.isin(ids(rr,[9],gap),sup).sum())
            detail.append(row)
    metrics = [k for k in detail[0] if k not in ("split","vehicle")]
    summary=[]
    for split in ("train","val","test","total"):
        group=[r for r in detail if split=="total" or r["split"]==split]
        out=dict(split=split,inferred_in_stride=gap,cells_in_saved_data=len(group),
            cells_with_used_windows=sum(r["used_windows"]>0 for r in group),
            fine_tuning_vehicles=sum(r["fine_tuning_capacity_label_instances"]>0 for r in group),
            evaluation_vehicles=sum(r["evaluation_label_instances"]>0 for r in group))
        for key in metrics:
            vals=[r[key] for r in group]
            out[key]=None if any(v is None for v in vals) else sum(vals)
        summary.append(out)
        print("\n"+"="*60+"\n"+split.upper())
        for k,v in out.items():
            if k!="split": print(f"{k}: {v:,}" if v is not None else f"{k}: N/A")
    args.output.mkdir(parents=True,exist_ok=True)
    write_csv(args.output/"EV_statistics_summary.csv", summary)
    write_csv(args.output/"EV_statistics_by_vehicle.csv", detail)
    if args.results:
        results=load_pickle(args.results)
        expected={r["vehicle"]:r["evaluation_label_instances"] for r in detail if r["evaluation_label_instances"]>0}
        observed={}
        for name, entry in results.items():
            soh=entry["soh"]
            lengths={k:np.asarray(soh[k]).size for k in ("true","base","transfer")}
            if len(set(lengths.values()))!=1:
                print("WARNING: result lengths disagree:", name,lengths)
            observed[name]=lengths["true"]
        print("\nSaved result vehicle count:",len(observed),"SOH labels:",sum(observed.values()))
        print("Missing expected results:",sorted(set(expected)-set(observed)))
        print("Unexpected results:",sorted(set(observed)-set(expected)))
        print("Length mismatches:",[(n,expected[n],observed[n]) for n in expected.keys() & observed.keys() if expected[n]!=observed[n]])
        print("This does not identify whether the manuscript metrics were calculated from base or transfer.")
    print("\nSaved two CSV files to:",args.output)
    if any(r["split"]=="test" and r["used_windows"]==0 for r in detail):
        print("WARNING: empty test windows can cause the original code to fail; counts do not prove a successful run.")
    print("Training labels are proxy labels; no laboratory checkpoint is loaded in the initial fleet training code.")
    print("Fine-tuning counts assume the stated alpha masks; common.py has not been audited.")
    print("Fine-tuning validation uses the same test loader with all capacity weights zero; original 25 validation vehicles are used for initial training.")
    print("No model, optimizer, or training code was executed.")

if __name__ == "__main__":
    main()
