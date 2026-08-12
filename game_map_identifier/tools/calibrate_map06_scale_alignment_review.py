"""Fit map_06 ROI-to-clean-template scale and render a four-panel review.

This is a review-only calibration tool.  It never changes runtime configuration.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


PACKAGE = Path(r"C:\Users\LD\Desktop\摸金工具\IdentityV_Cryptic_Notes_Assistant_V4.2")
DEBUG = PACKAGE / "assets" / "debug" / "map_06_scale_alignment_review"

TARGETS = (
    ("map_06_1st", PACKAGE / "assets" / "debug" / "semantic_cv_location" / "20260808_035818_298_map_06_1st" / "input_roi.png", PACKAGE / "data" / "templates" / "first_floor" / "map_06_1st.png"),
    ("map_06_2nd", PACKAGE / "assets" / "debug" / "semantic_cv_location" / "20260808_035412_918_map_06_2nd" / "input_roi.png", PACKAGE / "data" / "templates" / "second_floor" / "map_06_2nd.png"),
)


def read(path: Path) -> np.ndarray:
    value = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if value is None:
        raise RuntimeError(f"cannot read image: {path}")
    return value


def structure_pairs(roi: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Exclude the mostly-black HUD margins while retaining either map placement.
    non_dark = (gray > 18).astype(np.uint8) * 255
    non_dark = cv2.morphologyEx(non_dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = np.zeros_like(non_dark)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(non_dark, 8)
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area > 3000 and w > 250 and h > 180:
            mask[labels == i] = 255
    if cv2.countNonZero(mask) < 10000:
        mask = non_dark
    sift = cv2.SIFT_create(nfeatures=12000, contrastThreshold=0.008, edgeThreshold=8)
    source_kp, source_desc = sift.detectAndCompute(gray, mask)
    target_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    target_kp, target_desc = sift.detectAndCompute(target_gray, None)
    if source_desc is None or target_desc is None:
        raise RuntimeError("SIFT could not find structural features")
    matches = cv2.BFMatcher().knnMatch(source_desc, target_desc, k=2)
    good = [a for a, b in matches if a.distance < 0.76 * b.distance]
    if len(good) < 8:
        raise RuntimeError(f"only {len(good)} unambiguous matches")
    src = np.float32([source_kp[m.queryIdx].pt for m in good])
    dst = np.float32([target_kp[m.trainIdx].pt for m in good])
    affine, inlier_mask = cv2.estimateAffinePartial2D(
        src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2), method=cv2.RANSAC,
        ransacReprojThreshold=4.0, maxIters=30000, confidence=0.999,
    )
    if affine is None or inlier_mask is None or int(inlier_mask.sum()) < 6:
        raise RuntimeError("RANSAC could not establish structural point pairs")
    keep = inlier_mask.ravel().astype(bool)
    return src[keep], dst[keep]


def fit_scale(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sc = source.mean(axis=0)
    tc = target.mean(axis=0)
    centered = source - sc
    denom = float(np.sum(centered * centered))
    if denom <= 1e-6:
        raise RuntimeError("point pairs have insufficient spread")
    scale = float(np.sum(centered * (target - tc)) / denom)
    translation = tc - scale * sc
    matrix = np.float32([[scale, 0.0, translation[0]], [0.0, scale, translation[1]]])
    residuals = np.linalg.norm(source * scale + translation - target, axis=1)
    return matrix, residuals


def image_mask(source: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    mask = (gray > 15).astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def edge_panel(template: np.ndarray, warped: np.ndarray) -> np.ndarray:
    t = cv2.Canny(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), 50, 150)
    r = cv2.Canny(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), 50, 150)
    out = np.zeros((*t.shape, 3), dtype=np.uint8)
    out[t > 0] = (0, 0, 255)       # template red
    out[r > 0] = (255, 255, 0)     # ROI cyan
    out[(t > 0) & (r > 0)] = (255, 255, 255)
    return out


def checker(template: np.ndarray, warped: np.ndarray, valid: np.ndarray, tile: int = 90) -> np.ndarray:
    """Alternate template/ROI tiles, retaining template outside valid ROI coverage."""
    out = template.copy()
    for y in range(0, out.shape[0], tile):
        for x in range(0, out.shape[1], tile):
            if ((x // tile) + (y // tile)) % 2:
                tile_valid = valid[y:y + tile, x:x + tile]
                tile_out = out[y:y + tile, x:x + tile]
                tile_roi = warped[y:y + tile, x:x + tile]
                tile_out[tile_valid] = tile_roi[tile_valid]
    return out


def fit_panel(map_id: str, roi: np.ndarray, template: np.ndarray, matrix: np.ndarray, residuals: np.ndarray) -> np.ndarray:
    size = (template.shape[1], template.shape[0])
    warped = cv2.warpAffine(roi, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.warpAffine(image_mask(roi), matrix, size, flags=cv2.INTER_NEAREST) > 0
    overlay = template.copy()
    mixed = cv2.addWeighted(template, 0.5, warped, 0.5, 0.0)
    overlay[mask] = mixed[mask]
    panels = [template, overlay, checker(template, warped, mask), edge_panel(template, warped)]
    panel_w = 360
    panels = [cv2.resize(p, (panel_w, panel_w), interpolation=cv2.INTER_AREA) for p in panels]
    header_h, label_h = 88, 52
    canvas = np.full((header_h + label_h + panel_w, panel_w * 4, 3), (20, 12, 8), dtype=np.uint8)
    cv2.putText(canvas, f"{map_id} - structure-only fitted-scale alignment review", (18, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Full original ROI -> clean template | fitted scale={matrix[0,0]:.9f} | no rotation", (18, 61), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (210, 190, 175), 1, cv2.LINE_AA)
    labels = ("CLEAN TEMPLATE", "50 / 50 OVERLAY", "CHECKERBOARD", "EDGE CHECK")
    for i, label in enumerate(labels):
        x = i * panel_w + 12
        cv2.putText(canvas, label, (x, header_h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(canvas, "reference crop" if i == 0 else ("same template coordinates" if i == 1 else ("lines should continue" if i == 2 else "red template / cyan ROI / white overlap")), (x, header_h + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (190, 170, 155), 1, cv2.LINE_AA)
        canvas[header_h + label_h:header_h + label_h + panel_w, i * panel_w:(i + 1) * panel_w] = panels[i]
    return canvas


def main() -> int:
    DEBUG.mkdir(parents=True, exist_ok=True)
    summaries = []
    rendered = []
    for map_id, roi_path, template_path in TARGETS:
        roi, template = read(roi_path), read(template_path)
        source, target = structure_pairs(roi, template)
        matrix, residuals = fit_scale(source, target)
        point_pairs = [{"roi": [round(float(a), 3), round(float(b), 3)], "template": [round(float(c), 3), round(float(d), 3)]} for (a, b), (c, d) in zip(source, target)]
        summary = {"map_id": map_id, "roi_path": str(roi_path), "template_path": str(template_path), "fit_model": "uniform_scale_and_translation_no_rotation", "point_pair_count": len(point_pairs), "scale": float(matrix[0, 0]), "matrix_roi_to_template": matrix.tolist(), "point_rms_px": float(np.sqrt(np.mean(residuals ** 2))), "point_median_error_px": float(np.median(residuals)), "point_max_error_px": float(np.max(residuals)), "point_pairs": point_pairs}
        (DEBUG / f"{map_id}_point_pairs_fit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        panel = fit_panel(map_id, roi, template, matrix, residuals)
        cv2.imencode('.png', panel)[1].tofile(str(DEBUG / f"{map_id}_alignment_review.png"))
        rendered.append(panel)
        summaries.append(summary)
        print(f"{map_id}: scale={matrix[0,0]:.9f}, pairs={len(point_pairs)}, rms={np.sqrt(np.mean(residuals**2)):.3f}px, median={np.median(residuals):.3f}px, max={np.max(residuals):.3f}px")
    cv2.imencode('.png', np.vstack(rendered))[1].tofile(str(DEBUG / "map_06_all_alignment_review.png"))
    (DEBUG / "scale_fit_report.json").write_text(json.dumps({"version": 1, "fits": summaries}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(DEBUG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
