"""
Classify DSB 2018 images by modality based on color statistics.

Categories:
  - 'fluorescent_dark': dark background, bright nuclei (most common in stage1_train)
  - 'h_and_e':          H&E histology (pink/purple tissue, bright background)
  - 'fluorescent_inv':  inverted fluorescent (light bg, dark nuclei)
  - 'other':            everything else (DAPI, brightfield, etc.)

Usage:
    from nuclei_seg.image_type import classify_image, classify_dir
    label = classify_image(rgb_img)
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def image_color_stats(img: np.ndarray) -> dict:
    """img: HxWx3 RGB uint8."""
    return {
        "mean_r": float(img[..., 0].mean()),
        "mean_g": float(img[..., 1].mean()),
        "mean_b": float(img[..., 2].mean()),
        "overall_mean": float(img.mean()),
        "overall_std":  float(img.std()),
        # Saturation in HSV — H&E is colorful, fluorescent is near-grayscale
        "hsv_sat_mean": float(cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 1].mean()),
    }


def classify_image(img: np.ndarray) -> str:
    """
    Simple rule-based classifier.

    H&E: high mean + high saturation + R > G  (pink/purple tissue)
    Fluorescent dark: low overall mean (most pixels black background)
    Fluorescent inverted: high overall mean + low saturation + R~G~B
    Other: catch-all
    """
    s = image_color_stats(img)

    # Fluorescent dark: dark background dominates
    if s["overall_mean"] < 60:
        return "fluorescent_dark"

    # H&E: pinkish tissue, colorful, bright background
    if s["hsv_sat_mean"] > 40 and s["mean_r"] > s["mean_g"] and s["overall_mean"] > 100:
        return "h_and_e"

    # Fluorescent inverted: bright + grayscale
    if s["hsv_sat_mean"] < 30 and s["overall_mean"] > 100:
        return "fluorescent_inv"

    return "other"


def classify_dir(root: Path, subdir: str = None) -> dict[str, str]:
    """
    Walk root or root/subdir/<id>/images/<id>.png and return {image_id: type}.
    """
    out = {}
    base = root if subdir is None else root / subdir
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        img_id = d.name
        img_path = d / "images" / f"{img_id}.png"
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        out[img_id] = classify_image(img)
    return out


if __name__ == "__main__":
    import argparse
    import json
    from collections import Counter

    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=".")
    p.add_argument("--subdirs", nargs="+",
                   default=["stage1_train", "stage1_test", "stage2_test_final"])
    p.add_argument("--out_json", default="nuclei_seg/predictions/image_types.json")
    args = p.parse_args()

    data_root = Path(args.data_dir)
    all_results = {}
    for subdir in args.subdirs:
        d = data_root / subdir
        if not d.exists():
            print(f"  skip (not found): {subdir}")
            continue
        result = classify_dir(data_root, subdir)
        all_results[subdir] = result
        c = Counter(result.values())
        print(f"\n{subdir} ({len(result)} images):")
        for t, n in c.most_common():
            print(f"  {t:<22} {n:>4}  ({n*100/len(result):.1f}%)")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved -> {args.out_json}")
