"""Recalibrate map_06_2nd using only real map features, never fixed UI icons."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np


def package_root() -> Path:
    return next(path for path in Path("C:/Users/LD/Desktop").rglob("IdentityV_Cryptic_Notes_Assistant_V4.2") if path.is_dir())


PACKAGE = package_root()
MAP_ID = sys.argv[1] if len(sys.argv) > 1 else "map_06_2nd"
SAMPLES = PACKAGE / "assets" / "debug" / "semantic_cv_location"
OUT = PACKAGE / "assets" / "debug" / f"{MAP_ID}_point_pair_recalibration"
TEMPLATE_PATH = PACKAGE / "data" / "templates" / "second_floor" / f"{MAP_ID}.png"
PROCESSED_META = PACKAGE / "game_map_localizer" / "templates_processed" / MAP_ID / "meta.json"


def read(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unable to read: {path}")
    return image


def prospective_pairs(roi: np.ndarray, result: dict, target_keypoints, target_desc, crop_offset: np.ndarray):
    """Match only features in the saved map box and close to its prior map position."""
    x, y, width, height = (int(value) for value in result["observation_bbox"])
    scale = float(result["best_scale"])
    position = np.asarray(result["best_position"], dtype=np.float32)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    mask[y:y + height, x:x + width] = 255
    mask[gray < 18] = 0
    sift = cv2.SIFT_create(nfeatures=18000, contrastThreshold=0.004, edgeThreshold=8)
    source_keypoints, source_desc = sift.detectAndCompute(gray, mask)
    if source_desc is None:
        return None
    target_locations = np.float32([point.pt for point in target_keypoints])
    source, target = [], []
    for index, descriptor in enumerate(source_desc):
        expected = np.asarray(source_keypoints[index].pt, dtype=np.float32) * scale
        expected += position - scale * np.asarray([x, y], dtype=np.float32) + crop_offset
        nearby = np.flatnonzero(np.linalg.norm(target_locations - expected, axis=1) < 32.0)
        if len(nearby) < 2:
            continue
        distances = np.linalg.norm(target_desc[nearby] - descriptor, axis=1)
        order = np.argsort(distances)
        if distances[order[0]] < 0.77 * distances[order[1]]:
            source.append(source_keypoints[index].pt)
            target.append(target_keypoints[nearby[order[0]]].pt)
    if len(source) < 10:
        return None
    source = np.float32(source)
    target = np.float32(target)
    affine, keep = cv2.estimateAffinePartial2D(
        source.reshape(-1, 1, 2), target.reshape(-1, 1, 2), method=cv2.RANSAC,
        ransacReprojThreshold=3.0, maxIters=50000, confidence=0.999,
    )
    if affine is None or keep is None:
        return None
    keep = keep.ravel().astype(bool)
    source, target = source[keep], target[keep]
    linear_scale = float(np.hypot(affine[0, 0], affine[1, 0]))
    rotation = float(np.degrees(np.arctan2(affine[1, 0], affine[0, 0])))
    # Reject partial/false fits rather than allowing them to bias the scale.
    target_span = np.ptp(target, axis=0)
    if len(source) < 10 or not 0.55 <= linear_scale <= 0.65 or abs(rotation) > 2.0 or min(target_span) < 120:
        return None
    return source, target, linear_scale, rotation


def fit_shared_scale(groups):
    centered_source = np.concatenate([source - source.mean(axis=0) for source, _, _, _ in groups])
    centered_target = np.concatenate([target - target.mean(axis=0) for _, target, _, _ in groups])
    scale = float(np.sum(centered_source * centered_target) / np.sum(centered_source * centered_source))
    rows = []
    for source, target, _, _ in groups:
        translation = np.median(target - scale * source, axis=0)
        errors = np.linalg.norm(source * scale + translation - target, axis=1)
        rows.append((translation, errors))
    return scale, rows


def annotate(image: np.ndarray, points: np.ndarray, color, limit=10):
    output = image.copy()
    selected = np.linspace(0, len(points) - 1, min(limit, len(points)), dtype=int)
    for label, index in enumerate(selected, 1):
        x, y = np.round(points[index]).astype(int)
        cv2.circle(output, (x, y), 7, color, 2, cv2.LINE_AA)
        cv2.putText(output, str(label), (x + 8, y - 7), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
    return output


def review_row(roi, template, matrix, observation_bbox):
    template_view = cv2.resize(template, (325, 325), interpolation=cv2.INTER_AREA)
    warped = cv2.warpAffine(roi, matrix, (template.shape[1], template.shape[0]))
    x, y, width, height = (int(value) for value in observation_bbox)
    source_mask = np.zeros(roi.shape[:2], np.uint8)
    source_mask[max(0, y):min(roi.shape[0], y + height), max(0, x):min(roi.shape[1], x + width)] = 255
    mask = cv2.warpAffine(source_mask, matrix, (template.shape[1], template.shape[0]))
    valid = mask > 0
    aligned = template.copy()
    aligned[valid] = warped[valid]
    overlay = cv2.resize(cv2.addWeighted(template, .5, aligned, .5, 0), (325, 325), interpolation=cv2.INTER_AREA)
    checker = template.copy()
    tile = 32
    for row in range(0, template.shape[0], tile):
        for column in range(0, template.shape[1], tile):
            if (row // tile + column // tile) % 2:
                tile_mask = valid[row:row + tile, column:column + tile]
                tile_view = checker[row:row + tile, column:column + tile]
                tile_warped = warped[row:row + tile, column:column + tile]
                tile_view[tile_mask] = tile_warped[tile_mask]
    checker = cv2.resize(checker, (325, 325), interpolation=cv2.INTER_AREA)
    template_edges = cv2.Canny(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), 50, 150) > 0
    roi_edges = (cv2.Canny(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), 50, 150) > 0) & valid
    edge_view = np.zeros((*template_edges.shape, 3), np.uint8)
    edge_view[template_edges] = (0, 0, 255)
    edge_view[roi_edges] = (255, 255, 0)
    edge_view[template_edges & roi_edges] = (255, 255, 255)
    edge_view = cv2.resize(edge_view, (325, 325), interpolation=cv2.INTER_NEAREST)
    return template_view, overlay, checker, edge_view


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    template = read(TEMPLATE_PATH)
    target_keypoints, target_desc = cv2.SIFT_create(nfeatures=18000, contrastThreshold=0.004, edgeThreshold=8).detectAndCompute(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), None)
    crop_offset = np.asarray(json.loads(PROCESSED_META.read_text(encoding="utf-8"))["crop_offset"], dtype=np.float32)
    accepted = []
    rejected = []
    for folder in sorted(SAMPLES.glob(f"*_{MAP_ID}")):
        roi_path, result_path = folder / "input_roi.png", folder / "result.json"
        if not roi_path.is_file() or not result_path.is_file():
            continue
        roi = read(roi_path)
        match = prospective_pairs(roi, json.loads(result_path.read_text(encoding="utf-8-sig")), target_keypoints, target_desc, crop_offset)
        if match is None:
            rejected.append(folder.name)
            continue
        source, target, candidate_scale, rotation = match
        accepted.append((folder.name, roi_path, roi, source, target, candidate_scale, rotation))
    if len(accepted) < 2:
        raise RuntimeError("Insufficient independent real-map point-pair sets")
    scale, fitted = fit_shared_scale([(item[3], item[4], item[5], item[6]) for item in accepted])
    samples, all_errors = [], []
    for item, (translation, errors) in zip(accepted, fitted):
        name, roi_path, roi, source, target, candidate_scale, rotation = item
        matrix = np.float32([[scale, 0.0, translation[0]], [0.0, scale, translation[1]]])
        result = json.loads((Path(roi_path).parent / "result.json").read_text(encoding="utf-8-sig"))
        samples.append({
            "sample": name, "roi_path": str(roi_path), "candidate_scale": candidate_scale, "candidate_rotation_deg": rotation,
            "point_pair_count": int(len(source)), "matrix_roi_to_template": matrix.tolist(), "point_rms_px": float(np.sqrt(np.mean(errors ** 2))),
            "observation_bbox": result["observation_bbox"],
            "point_pairs": [{"roi": [round(float(x), 3), round(float(y), 3)], "template": [round(float(a), 3), round(float(b), 3)]} for (x, y), (a, b) in zip(source, target)],
        })
        all_errors.extend(errors.tolist())
    calibration = {
        "map_id": MAP_ID, "fit_model": "shared_uniform_scale_with_per_roi_translation_no_rotation", "scale": scale,
        "accepted_samples": samples, "rejected_samples": rejected, "point_pair_count": int(sum(item["point_pair_count"] for item in samples)),
        "point_rms_px": float(np.sqrt(np.mean(np.square(all_errors)))), "point_median_error_px": float(np.median(all_errors)), "point_max_error_px": float(np.max(all_errors)),
    }
    (OUT / f"{MAP_ID}_point_pair_fit.json").write_text(json.dumps(calibration, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    row_h, meta, panel_h = 365, 170, 325
    canvas = np.full((110 + row_h * len(samples), meta + 4 * 325, 3), (20, 12, 8), np.uint8)
    cv2.putText(canvas, f"{MAP_ID} - real-map point-pair recalibration", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, .75, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"shared uniform scale={scale:.9f} | no rotation | {len(samples)} reliable ROIs | {calibration['point_pair_count']} point pairs", (18, 62), cv2.FONT_HERSHEY_SIMPLEX, .43, (215, 195, 175), 1, cv2.LINE_AA)
    for x, label in ((meta, "CLEAN TEMPLATE"), (meta + 325, "FITTED 50 / 50 OVERLAY"), (meta + 650, "CHECKERBOARD"), (meta + 975, "EDGE CHECK")):
        cv2.putText(canvas, label, (x + 10, 98), cv2.FONT_HERSHEY_SIMPLEX, .42, (245, 245, 245), 1, cv2.LINE_AA)
    y = 110
    for detail, item in zip(samples, accepted):
        name, roi_path, roi, source, target, _, _ = item
        matrix = np.asarray(detail["matrix_roi_to_template"], dtype=np.float32)
        panels = review_row(roi, template, matrix, detail["observation_bbox"])
        cv2.putText(canvas, name[:22], (10, y + 24), cv2.FONT_HERSHEY_SIMPLEX, .31, (235, 220, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"pairs {detail['point_pair_count']}", (10, y + 47), cv2.FONT_HERSHEY_SIMPLEX, .31, (190, 170, 155), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"RMS {detail['point_rms_px']:.2f}px", (10, y + 67), cv2.FONT_HERSHEY_SIMPLEX, .31, (190, 170, 155), 1, cv2.LINE_AA)
        canvas[y:y + panel_h, meta:meta + 325] = panels[0]
        canvas[y:y + panel_h, meta + 325:meta + 650] = panels[1]
        canvas[y:y + panel_h, meta + 650:meta + 975] = panels[2]
        canvas[y:y + panel_h, meta + 975:meta + 1300] = panels[3]
        y += row_h
    cv2.imencode(".png", canvas)[1].tofile(str(OUT / f"{MAP_ID}_point_pair_review.png"))
    print(json.dumps({key: calibration[key] for key in ("scale", "point_pair_count", "point_rms_px", "point_median_error_px", "point_max_error_px", "rejected_samples")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
