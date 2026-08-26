from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from repair_map15_second_floor_template import (
    estimate_reference_to_template,
    imread,
    imwrite,
    match_background_color,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Repair the incomplete map_15 second-floor route map.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    reference = imread(args.reference)
    target = imread(args.target)
    affine, report = estimate_reference_to_template(reference, target)
    aligned = cv2.warpAffine(
        reference,
        affine,
        (target.shape[1], target.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    valid = cv2.warpAffine(
        np.full(reference.shape[:2], 255, dtype=np.uint8),
        affine,
        (target.shape[1], target.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    background_corrected, color_report = match_background_color(
        aligned, target, cv2.bitwise_not(valid)
    )
    aligned_hsv = cv2.cvtColor(aligned, cv2.COLOR_BGR2HSV)
    dark_background = (aligned_hsv[:, :, 2] < 72)[:, :, None]
    aligned = np.where(dark_background, background_corrected, aligned)

    # The complete reference supplies the real left structure and its dashed
    # route. The current Lianghapi legend and the already-correct right half
    # remain byte-for-byte unchanged outside this softly feathered region.
    patch_mask = np.zeros(target.shape[:2], dtype=np.uint8)
    cv2.rectangle(patch_mask, (18, 0), (374, 538), 255, thickness=-1)
    patch_mask = cv2.bitwise_and(patch_mask, valid)
    soft = cv2.GaussianBlur(patch_mask, (0, 0), sigmaX=4.0, sigmaY=4.0)
    soft[:8, :] = patch_mask[:8, :]
    alpha = soft.astype(np.float32)[:, :, None] / 255.0
    candidate = np.clip(
        aligned.astype(np.float32) * alpha + target.astype(np.float32) * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)

    changed = cv2.cvtColor(cv2.absdiff(candidate, target), cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(changed > 1)
    report.update(color_report)
    report.update(
        {
            "patch_rectangle": [18, 0, 374, 538],
            "changed_pixel_count": int(np.count_nonzero(changed > 1)),
            "changed_bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None,
            "unchanged_below_legend_start": bool(np.count_nonzero(changed[680:, :]) == 0),
        }
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    imwrite(args.output_dir / "reference_aligned.png", aligned)
    imwrite(args.output_dir / "map_15_2nd_route_repaired_candidate.png", candidate)
    encoded_ok, encoded = cv2.imencode(
        ".jpg", candidate, [cv2.IMWRITE_JPEG_QUALITY, 98, cv2.IMWRITE_JPEG_OPTIMIZE, 1]
    )
    if not encoded_ok:
        raise RuntimeError("Unable to encode the repaired route map as JPEG")
    encoded.tofile(args.output_dir / "map_15_2nd_route_repaired_candidate.jpg")
    imwrite(args.output_dir / "before_after.png", np.hstack([target, candidate]))
    detail = np.hstack([target[:570, :410], candidate[:570, :410]])
    imwrite(args.output_dir / "before_after_left_detail.png", detail)
    (args.output_dir / "repair_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
