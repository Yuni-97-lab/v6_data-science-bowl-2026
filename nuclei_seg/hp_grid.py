"""
Per-type Cellpose hyperparameter grid search on stage1_train val fold.

Searches over (flow_threshold, cellprob_threshold) per image type.

Usage:
    python -m nuclei_seg.hp_grid --data_dir . --types_json nuclei_seg/predictions/image_types.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from tqdm import tqdm

from cellpose import models as cp_models

from nuclei_seg.metric import instance_map_score


def load_gt(stage1_train_dir: Path, img_id: str) -> np.ndarray:
    mask_dir = stage1_train_dir / img_id / "masks"
    mask_paths = sorted(mask_dir.glob("*.png"))
    sample = cv2.imread(str(mask_paths[0]), cv2.IMREAD_GRAYSCALE)
    h, w = sample.shape
    labeled = np.zeros((h, w), dtype=np.int32)
    for i, mp in enumerate(mask_paths):
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        labeled[m > 127] = i + 1
    return labeled


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",   default=".")
    p.add_argument("--types_json", default="nuclei_seg/predictions/image_types.json")
    p.add_argument("--fold",       type=int, default=0)
    p.add_argument("--n_folds",    type=int, default=4)
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--out_csv",    default="nuclei_seg/predictions/hp_grid.csv")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    types = json.load(open(args.types_json))["stage1_train"]

    # Use VAL fold for tuning (avoid overfitting train fold)
    train_root = Path(args.data_dir) / "stage1_train"
    all_ids = sorted(types.keys())
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    _, val_idx = list(kf.split(all_ids))[args.fold]
    val_ids = [all_ids[i] for i in val_idx]

    by_type = defaultdict(list)
    for img_id in val_ids:
        by_type[types[img_id]].append(img_id)
    print(f"Val fold by type:")
    for t, ids in by_type.items():
        print(f"  {t}: {len(ids)}")

    cp = cp_models.CellposeModel(gpu=(device == "cuda"))

    # Grid: cpsam flow_threshold default 0.4, cellprob_threshold default 0.0
    flow_grid = [0.0, 0.2, 0.4, 0.6, 0.8]
    cellprob_grid = [-2.0, -1.0, 0.0, 1.0, 2.0]

    rows = []
    for t, ids in by_type.items():
        if len(ids) < 3:
            print(f"  skip type '{t}' (too few val images)")
            continue
        print(f"\n=== Type: {t} (n={len(ids)}) ===")

        # Cache predictions at default first to save compute
        for ft in flow_grid:
            for cpt in cellprob_grid:
                scores = []
                for img_id in ids:
                    img_path = train_root / img_id / "images" / f"{img_id}.png"
                    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
                    try:
                        gt = load_gt(train_root, img_id)
                    except Exception:
                        continue
                    masks, _, _ = cp.eval(
                        img, diameter=None, channels=[0, 0],
                        flow_threshold=ft, cellprob_threshold=cpt,
                    )
                    pred = masks.astype(np.int32)
                    scores.append(instance_map_score(gt, pred))

                mean_score = float(np.mean(scores))
                rows.append({
                    "type": t,
                    "flow_threshold": ft,
                    "cellprob_threshold": cpt,
                    "n_images": len(scores),
                    "mAP": mean_score,
                })
                print(f"  ft={ft:.1f} cpt={cpt:+.1f} -> mAP={mean_score:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    print(f"\nSaved -> {args.out_csv}")

    # Summary: best per type
    print("\n" + "=" * 60)
    print("  Best (flow_threshold, cellprob_threshold) per type")
    print("=" * 60)
    best_per_type = {}
    for t, sub in df.groupby("type"):
        best = sub.loc[sub["mAP"].idxmax()]
        baseline = sub[(sub["flow_threshold"] == 0.4) & (sub["cellprob_threshold"] == 0.0)]
        baseline_mAP = baseline["mAP"].iloc[0] if len(baseline) else float("nan")
        delta = best["mAP"] - baseline_mAP
        print(f"  {t:<22} ft={best['flow_threshold']:.1f} cpt={best['cellprob_threshold']:+.1f} "
              f"mAP={best['mAP']:.4f} (default={baseline_mAP:.4f}, Δ {delta:+.4f})")
        best_per_type[t] = {
            "flow_threshold": float(best["flow_threshold"]),
            "cellprob_threshold": float(best["cellprob_threshold"]),
            "mAP": float(best["mAP"]),
            "baseline_mAP": float(baseline_mAP),
        }

    json_path = Path(args.out_csv).parent / "hp_best_per_type.json"
    with open(json_path, "w") as f:
        json.dump(best_per_type, f, indent=2)
    print(f"\nBest hyperparameters -> {json_path}")


if __name__ == "__main__":
    main()
