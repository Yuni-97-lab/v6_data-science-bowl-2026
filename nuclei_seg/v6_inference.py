"""
v6 inference: type-aware pipeline.

For each test image:
  1. Classify into {fluorescent_dark, fluorescent_inv, h_and_e, other}
  2. If h_and_e and a specialist model is provided -> use specialist
  3. Otherwise -> use base cpsam zero-shot
  4. Apply per-type hyperparameters (flow_threshold, cellprob_threshold)

Usage:
    python -m nuclei_seg.v6_inference \\
        --data_dir . \\
        --types_json nuclei_seg/predictions/image_types.json \\
        --hp_json nuclei_seg/predictions/hp_best_per_type.json \\
        --he_specialist nuclei_seg/weights/he_specialist/models/cpsam_he_specialist \\
        --solution_csv stage1_solution.csv/stage1_solution.csv \\
        --stage both \\
        --out_csv submission_v6.csv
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
from tqdm import tqdm

from cellpose import models as cp_models

from nuclei_seg.image_type import classify_image
from nuclei_seg.metric import instance_map_score
from nuclei_seg.utils import load_gt_instance_maps, rle_encode


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",      default=".")
    p.add_argument("--types_json",    default="nuclei_seg/predictions/image_types.json")
    p.add_argument("--hp_json",       default="nuclei_seg/predictions/hp_best_per_type.json")
    p.add_argument("--he_specialist", default=None,
                   help="Path to H&E specialist weights. None = use base cpsam for H&E too.")
    p.add_argument("--solution_csv",  default="stage1_solution.csv/stage1_solution.csv")
    p.add_argument("--stage",         choices=["stage1", "both"], default="both")
    p.add_argument("--out_csv",       default="nuclei_seg/predictions/v6_submission.csv")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load image type classifications (precomputed) and best hyperparameters
    types_per_subdir = json.load(open(args.types_json))

    if Path(args.hp_json).exists():
        hp_per_type = json.load(open(args.hp_json))
        print(f"Loaded HP per type:")
        for t, hp in hp_per_type.items():
            print(f"  {t}: ft={hp['flow_threshold']}, cpt={hp['cellprob_threshold']}")
    else:
        hp_per_type = {}
        print("No HP json found, using cpsam defaults for all types.")

    def hp(t):
        if t in hp_per_type:
            return hp_per_type[t]["flow_threshold"], hp_per_type[t]["cellprob_threshold"]
        return 0.4, 0.0  # cpsam defaults

    # Models
    base_model = cp_models.CellposeModel(gpu=(device == "cuda"))
    print("Loaded base cpsam (zero-shot)")
    he_model = None
    if args.he_specialist:
        he_model = cp_models.CellposeModel(gpu=(device == "cuda"),
                                           pretrained_model=args.he_specialist)
        print(f"Loaded H&E specialist: {args.he_specialist}")

    data_root = Path(args.data_dir)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    gt_maps = load_gt_instance_maps(args.solution_csv)
    print(f"GT instances loaded for {len(gt_maps)} stage1 images")

    subdirs = ["stage1_test"]
    if args.stage == "both":
        subdirs.append("stage2_test_final")

    test_ids: list[tuple[str, str]] = []
    for subdir in subdirs:
        d = data_root / subdir
        if d.exists():
            ids = sorted(p.name for p in d.iterdir() if p.is_dir())
            print(f"{subdir}: {len(ids)} images")
            test_ids.extend((subdir, i) for i in ids)
    print(f"Total: {len(test_ids)} images")

    submission_rows = []
    per_image_scores = []
    type_counts = defaultdict(int)

    for subdir, img_id in tqdm(test_ids, desc="v6 inference"):
        img = cv2.imread(str(data_root / subdir / img_id / "images" / f"{img_id}.png"),
                         cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Use precomputed type if available, else classify
        t = types_per_subdir.get(subdir, {}).get(img_id) or classify_image(img)
        type_counts[t] += 1

        ft, cpt = hp(t)

        # Pick model
        if t == "h_and_e" and he_model is not None:
            model = he_model
        else:
            model = base_model

        masks, _, _ = model.eval(img, diameter=None, channels=[0, 0],
                                  flow_threshold=ft, cellprob_threshold=cpt)
        pred = masks.astype(np.int32)

        nucleus_ids = np.unique(pred)
        nucleus_ids = nucleus_ids[nucleus_ids > 0]
        if len(nucleus_ids) == 0:
            submission_rows.append({"ImageId": img_id, "EncodedPixels": "1 1"})
        else:
            for nid in nucleus_ids:
                submission_rows.append({"ImageId": img_id,
                                        "EncodedPixels": rle_encode((pred == nid).astype(np.uint8))})

        if img_id in gt_maps:
            gt = gt_maps[img_id]
            if pred.shape != gt.shape:
                pred = cv2.resize(pred.astype(np.float32), (gt.shape[1], gt.shape[0]),
                                  interpolation=cv2.INTER_NEAREST).astype(np.int32)
            per_image_scores.append({"ImageId": img_id, "type": t,
                                     "AP": instance_map_score(gt, pred)})

    pd.DataFrame(submission_rows).to_csv(args.out_csv, index=False)
    print(f"\nSubmission saved -> {args.out_csv}")

    print("\nType distribution in test:")
    for t, n in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {t:<22} {n:>5}")

    if per_image_scores:
        scores_df = pd.DataFrame(per_image_scores)
        print("\n" + "=" * 60)
        print(f"  v6 vs stage1_solution ({len(scores_df)} images)")
        print("=" * 60)
        print(f"  Mean AP:   {scores_df['AP'].mean():.4f}")
        print(f"  Median:    {scores_df['AP'].median():.4f}")
        print(f"  Min / Max: {scores_df['AP'].min():.4f} / {scores_df['AP'].max():.4f}")
        print()
        print("  Mean AP per type:")
        for t, sub in scores_df.groupby("type"):
            print(f"    {t:<22} {sub['AP'].mean():.4f}  (n={len(sub)})")
        scores_df.to_csv(Path(args.out_csv).parent / "v6_per_image.csv", index=False)


if __name__ == "__main__":
    main()
