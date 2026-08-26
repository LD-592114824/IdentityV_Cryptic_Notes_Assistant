from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def imread(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unable to read image: {path}")
    return image


def imwrite(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise RuntimeError(f"Unable to encode image: {path}")
    encoded.tofile(path)


def estimate_reference_to_template(reference: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, dict]:
    detector = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.02)
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    tpl_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

    ref_mask = np.zeros(reference.shape[:2], dtype=np.uint8)
    tpl_mask = np.zeros(template.shape[:2], dtype=np.uint8)
    ref_mask[180 : min(reference.shape[0], 720), 320:840] = 255
    tpl_mask[180:720, 320:840] = 255

    ref_keys, ref_desc = detector.detectAndCompute(ref_gray, ref_mask)
    tpl_keys, tpl_desc = detector.detectAndCompute(tpl_gray, tpl_mask)
    if ref_desc is None or tpl_desc is None:
        raise RuntimeError("Not enough features for registration")

    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(ref_desc, tpl_desc, k=2)
    good = [a for a, b in pairs if a.distance < 0.72 * b.distance]
    if len(good) < 6:
        raise RuntimeError(f"Not enough reliable feature matches: {len(good)}")

    ref_points = np.float32([ref_keys[item.queryIdx].pt for item in good])
    tpl_points = np.float32([tpl_keys[item.trainIdx].pt for item in good])
    affine, inliers = cv2.estimateAffinePartial2D(
        ref_points,
        tpl_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=1.25,
        maxIters=10000,
        confidence=0.999,
        refineIters=50,
    )
    if affine is None or inliers is None:
        raise RuntimeError("Reference-to-template registration failed")

    inlier_mask = inliers.ravel().astype(bool)
    predicted = cv2.transform(ref_points[None, :, :], affine)[0]
    errors = np.linalg.norm(predicted - tpl_points, axis=1)
    linear = affine[:, :2]
    scale = float(np.sqrt(abs(np.linalg.det(linear))))
    rotation = float(np.degrees(np.arctan2(linear[1, 0], linear[0, 0])))
    report = {
        "affine_reference_to_template": affine.tolist(),
        "feature_matches": len(good),
        "inliers": int(inlier_mask.sum()),
        "inlier_ratio": float(inlier_mask.mean()),
        "inlier_error_mean_px": float(errors[inlier_mask].mean()),
        "inlier_error_max_px": float(errors[inlier_mask].max()),
        "scale": scale,
        "rotation_degrees": rotation,
    }
    return affine, report


def annotation_mask(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0, 80, 65]), np.array([9, 255, 255])),
        cv2.inRange(hsv, np.array([170, 80, 65]), np.array([179, 255, 255])),
    )
    yellow = cv2.inRange(hsv, np.array([18, 105, 145]), np.array([38, 255, 255]))
    mask = cv2.bitwise_or(red, yellow)
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


def match_background_color(reference: np.ndarray, template: np.ndarray, blocked: np.ndarray) -> tuple[np.ndarray, dict]:
    hsv_ref = cv2.cvtColor(reference, cv2.COLOR_BGR2HSV)
    hsv_tpl = cv2.cvtColor(template, cv2.COLOR_BGR2HSV)
    sample = np.zeros(template.shape[:2], dtype=bool)
    sample[120:710, 270:860] = True
    sample &= blocked == 0
    sample &= hsv_ref[:, :, 2] < 70
    sample &= hsv_tpl[:, :, 2] < 70

    corrected = reference.astype(np.float32)
    transforms: list[dict[str, float]] = []
    for channel in range(3):
        source = reference[:, :, channel][sample].astype(np.float32)
        target = template[:, :, channel][sample].astype(np.float32)
        src_mean, src_std = float(np.mean(source)), float(np.std(source))
        dst_mean, dst_std = float(np.mean(target)), float(np.std(target))
        gain = dst_std / max(src_std, 1e-6)
        offset = dst_mean - gain * src_mean
        corrected[:, :, channel] = corrected[:, :, channel] * gain + offset
        transforms.append({"gain": gain, "offset": offset})
    return np.clip(corrected, 0, 255).astype(np.uint8), {"background_bgr_transforms": transforms}


def generate_candidate(reference_aligned: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    annotations = annotation_mask(reference_aligned)
    # JPEG compression leaves a low-saturation fringe around the dashed route.
    # Mask its registered centerline explicitly so no route color can survive.
    cv2.line(annotations, (201, 120), (201, 451), 255, thickness=11)
    cv2.line(annotations, (201, 451), (270, 451), 255, thickness=11)
    cleaned = cv2.inpaint(reference_aligned, annotations, 9.0, cv2.INPAINT_TELEA)
    cleaned, color_report = match_background_color(cleaned, template, annotations)
    # The vertical route sits on both background and corridor. Reuse the
    # parallel clean strip to retain the horizontal floor boundary sharply.
    cleaned[332:466, 194:209] = cleaned[332:466, 211:226]

    # The triangular room in the reference is slightly desaturated by JPEG
    # compression. Keep its pixels and geometry, but restore the same HSV
    # semantic range used by every other clean room in the template.
    hsv_cleaned = cv2.cvtColor(cleaned, cv2.COLOR_BGR2HSV)
    triangle_roi = hsv_cleaned[498:586, 46:126]
    triangle_gate = np.zeros(triangle_roi.shape[:2], dtype=np.uint8)
    cv2.fillPoly(
        triangle_gate,
        [np.array([[5, 7], [72, 7], [57, 83], [18, 83]], dtype=np.int32)],
        255,
    )
    bright = cv2.inRange(triangle_roi, np.array([0, 8, 58]), np.array([179, 255, 190]))
    triangle_mask = cv2.bitwise_and(triangle_gate, bright)
    triangle_mask = cv2.morphologyEx(
        triangle_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    room_pixels = triangle_mask > 0
    triangle_roi[:, :, 0][room_pixels] = np.clip(triangle_roi[:, :, 0][room_pixels], 8, 20)
    triangle_roi[:, :, 1][room_pixels] = np.maximum(triangle_roi[:, :, 1][room_pixels], 52)
    cleaned = cv2.cvtColor(hsv_cleaned, cv2.COLOR_HSV2BGR)

    height, width = template.shape[:2]
    repair_mask = np.zeros((height, width), dtype=np.uint8)
    # This contains the entire incorrect red guessed region and the complete
    # left-hand structure visible in the reference. The right edge is kept
    # hard so the recovered corridor connects at the original map coordinate.
    repair_polygon = np.array(
        [[34, 332], [260, 332], [260, 465], [232, 465], [232, 600], [34, 600]],
        dtype=np.int32,
    )
    cv2.fillPoly(repair_mask, [repair_polygon], 255)
    soft = cv2.GaussianBlur(repair_mask, (0, 0), sigmaX=4.0, sigmaY=4.0)
    soft[:, 222:261] = repair_mask[:, 222:261]
    alpha = soft.astype(np.float32)[:, :, None] / 255.0
    candidate = np.clip(cleaned.astype(np.float32) * alpha + template.astype(np.float32) * (1.0 - alpha), 0, 255)
    candidate = candidate.astype(np.uint8)

    changed = cv2.absdiff(candidate, template)
    changed_gray = cv2.cvtColor(changed, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(changed_gray > 1)
    report = {
        **color_report,
        "repair_polygon": repair_polygon.tolist(),
        "changed_pixel_count": int(np.count_nonzero(changed_gray > 1)),
        "changed_bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None,
        "annotation_pixels_removed": int(cv2.countNonZero(cv2.bitwise_and(annotations, repair_mask))),
    }
    return candidate, annotations, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Repair the missing structure in the map_15 second-floor clean template.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    reference = imread(args.reference)
    template = imread(args.template)
    affine, report = estimate_reference_to_template(reference, template)
    aligned = cv2.warpAffine(
        reference,
        affine,
        (template.shape[1], template.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    blend = cv2.addWeighted(template, 0.5, aligned, 0.5, 0.0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    imwrite(args.output_dir / "reference_aligned.png", aligned)
    imwrite(args.output_dir / "registration_blend.png", blend)
    (args.output_dir / "registration_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.analyze_only:
        return 0
    candidate, annotations, repair_report = generate_candidate(aligned, template)
    report.update(repair_report)
    imwrite(args.output_dir / "annotation_mask.png", annotations)
    imwrite(args.output_dir / "map_15_2nd_repaired_candidate.png", candidate)
    comparison = np.hstack([template, candidate])
    imwrite(args.output_dir / "before_after.png", comparison)
    detail = np.hstack([template[315:620, 15:285], candidate[315:620, 15:285]])
    imwrite(
        args.output_dir / "before_after_left_detail_2x.png",
        cv2.resize(detail, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST),
    )
    (args.output_dir / "registration_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(repair_report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
