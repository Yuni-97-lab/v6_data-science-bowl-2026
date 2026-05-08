"""
Zero-shot evaluation of Cellpose 4 (cpsam) on DSB 2018 stage1_test.

Usage:
    python -m nuclei_seg.cellpose_eval \\
        --data_dir . \\
        --solution_csv stage1_solution.csv/stage1_solution.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from cellpose import models

from nuclei_seg.metric import instance_map_score
from nuclei_seg.utils import load_gt_instance_maps, rle_encode


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",     default=".")
    p.add_argument("--solution_csv", default="stage1_solution.csv/stage1_solution.csv")
    p.add_argument("--out_csv",      default="nuclei_seg/predictions/cellpose_submission.csv")
    p.add_argument("--diameter",     type=float, default=None,
                   help="Approximate cell diameter. None = auto-estimate per image.")
    p.add_argument("--stage",        choices=["stage1", "both"], default="stage1",
                   help="Evaluate stage1_test only, or both stages")
    p.add_argument("--pretrained",   default=None,
                   help="Path to fine-tuned Cellpose weights. None = built-in cpsam.")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Cellpose 4 default = cpsam (SAM-based, strongest generalist).
    # Pass --pretrained <path> to use a fine-tuned model instead.
    if args.pretrained:
        print(f"Loading fine-tuned Cellpose model: {args.pretrained}")
        model = models.CellposeModel(gpu=(device == "cuda"), pretrained_model=args.pretrained)
    else:
        model = models.CellposeModel(gpu=(device == "cuda"))
    print(f"Loaded Cellpose model on {device}")

    data_root = Path(args.data_dir)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)

    gt_maps = load_gt_instance_maps(args.solution_csv)
    print(f"GT instances loaded for {len(gt_maps)} images")

    # Collect test images
    subdirs = [("stage1_test", "Stage 1")]
    if args.stage == "both":
        subdirs.append(("stage2_test_final", "Stage 2"))

    all_test_ids: list[tuple[str, str]] = []
    for subdir, label in subdirs:
        d = data_root / subdir
        if d.exists():
            ids = sorted(p.name for p in d.iterdir() if p.is_dir())
            print(f"{label} ({subdir}): {len(ids)} images")
            all_test_ids.extend((subdir, img_id) for img_id in ids)

    print(f"Total test images: {len(all_test_ids)}")

    submission_rows = []
    per_image_scores = []

    for subdir, img_id in tqdm(all_test_ids, desc="Cellpose"):
        img_path = data_root / subdir / img_id / "images" / f"{img_id}.png"
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Cellpose expects HxWx3 numpy. eval returns labeled mask directly.
        masks, flows, styles = model.eval(
            img,
            diameter=args.diameter,
            channels=[0, 0],   # use grayscale (auto-converted)
        )
        pred_inst = masks.astype(np.int32)

        # Build submission rows
        nucleus_ids = np.unique(pred_inst)
        nucleus_ids = nucleus_ids[nucleus_ids > 0]
        if len(nucleus_ids) == 0:
            submission_rows.append({"ImageId": img_id, "EncodedPixels": "1 1"})
        else:
            for nid in nucleus_ids:
                mask = (pred_inst == nid).astype(np.uint8)
                submission_rows.append({"ImageId": img_id, "EncodedPixels": rle_encode(mask)})

        # Score against GT if available
        if img_id in gt_maps:
            gt_inst = gt_maps[img_id]
            if pred_inst.shape != gt_inst.shape:
                pred_inst = cv2.resize(
                    pred_inst.astype(np.float32),
                    (gt_inst.shape[1], gt_inst.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(np.int32)
            score = instance_map_score(gt_inst, pred_inst)
            per_image_scores.append({"ImageId": img_id, "AP": score})

    pd.DataFrame(submission_rows).to_csv(args.out_csv, index=False)
    print(f"\nSubmission saved -> {args.out_csv}")

    if per_image_scores:
        scores_df = pd.DataFrame(per_image_scores).sort_values("AP")
        mean_score = scores_df["AP"].mean()
        print("\n" + "=" * 52)
        print(f"  Cellpose (cpsam) zero-shot vs stage1_solution")
        print("=" * 52)
        print(f"  Mean AP : {mean_score:.4f}")
        print(f"  Median  : {scores_df['AP'].median():.4f}")
        print(f"  Min     : {scores_df['AP'].min():.4f}")
        print(f"  Max     : {scores_df['AP'].max():.4f}")
        print("=" * 52)
        score_path = Path(args.out_csv).parent / "cellpose_per_image_scores.csv"
        scores_df.to_csv(score_path, index=False)
        print(f"  Per-image scores -> {score_path}")


if __name__ == "__main__":
    main()
