"""
Shared utilities:
  - RLE encode / decode  (Kaggle DSB 2018 format)
  - Watershed post-processing  (binary mask → instance labels)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from skimage import measure
from skimage.morphology import dilation, rectangle as _rectangle
from skimage.segmentation import watershed
from scipy import ndimage as ndi


def footprint_rectangle(shape):
    """Compat shim: scikit-image >=0.25 uses footprint_rectangle((h, w)),
    older versions use rectangle(h, w)."""
    return _rectangle(*shape)


def load_gt_instance_maps(solution_csv: str) -> dict[str, np.ndarray]:
    """
    Parse stage1_solution.csv (one row per nucleus, RLE-encoded) and return
    {image_id: labeled instance map (H, W int32)}.
    """
    df = pd.read_csv(solution_csv)
    gt_maps: dict[str, np.ndarray] = {}
    for img_id, group in df.groupby("ImageId"):
        h = int(group["Height"].iloc[0])
        w = int(group["Width"].iloc[0])
        labeled = np.zeros((h, w), dtype=np.int32)
        nucleus_idx = 1
        for _, row in group.iterrows():
            if not isinstance(row["EncodedPixels"], str):
                continue
            single_mask = rle_decode(row["EncodedPixels"], (h, w))
            labeled[single_mask > 0] = nucleus_idx
            nucleus_idx += 1
        gt_maps[str(img_id)] = labeled
    return gt_maps


# ---------------------------------------------------------------------------
# RLE
# ---------------------------------------------------------------------------

def rle_encode(mask: np.ndarray) -> str:
    """
    Encode binary mask (H, W) to run-length string.
    Pixels are indexed column-major (Kaggle convention).
    """
    pixels = mask.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs   = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def rle_decode(rle_string: str, shape: tuple[int, int]) -> np.ndarray:
    """
    Decode run-length string to binary mask of given (H, W).
    """
    h, w   = shape
    mask   = np.zeros(h * w, dtype=np.uint8)
    if not isinstance(rle_string, str) or rle_string.strip() == "":
        return mask.reshape(h, w)

    nums = list(map(int, rle_string.split()))
    starts, lengths = nums[::2], nums[1::2]
    for s, l in zip(starts, lengths):
        mask[s - 1 : s - 1 + l] = 1          # 1-indexed
    return mask.reshape(w, h).T               # column-major → row-major


# ---------------------------------------------------------------------------
# Post-processing: binary → instance label map
# ---------------------------------------------------------------------------

def postprocess_to_instance_map(
    body_prob: np.ndarray,
    body_border: np.ndarray | None = None,
    body_thresh: float = 0.5,
    border_thresh: float = 0.3,
    min_nucleus_size: int = 10,
) -> np.ndarray:
    """
    Convert predicted body (and optional border) probability maps to an
    instance label map where each nucleus gets a unique positive integer.

    Strategy (mirrors topcoders post-processing):
      1. Threshold body mask
      2. Subtract predicted border to separate touching nuclei
      3. Distance-transform to find seed points
      4. Watershed from seeds into body mask
      5. Remove tiny objects
    """
    body_bin = (body_prob >= body_thresh).astype(np.uint8)

    if body_border is not None:
        border_bin = (body_border >= border_thresh).astype(np.uint8)
        seeds_bin  = np.clip(body_bin - border_bin, 0, 1)
    else:
        seeds_bin = body_bin.copy()

    # Distance transform → seeds
    distance = ndi.distance_transform_edt(seeds_bin)
    seeds_labeled = measure.label(distance > 0.3 * distance.max())

    # Watershed into the full body mask
    ws = watershed(-distance, seeds_labeled, mask=body_bin)

    # Remove very small objects
    for region in measure.regionprops(ws):
        if region.area < min_nucleus_size:
            ws[ws == region.label] = 0

    return ws.astype(np.int32)
