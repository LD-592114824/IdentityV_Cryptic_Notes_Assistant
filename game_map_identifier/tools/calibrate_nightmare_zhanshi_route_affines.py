"""Build review-only clean-template to Zhanshi route-map affines for nightmare layouts.

Each Zhanshi route map contains B1, 1F and 2F.  This tool matches each clean
floor template to its corresponding region of the combined route image, keeps
only RANSAC inliers located on non-black map structure, selects spatially
distributed point pairs, and writes matrices plus a browser review page.  It
does not change the runtime affine configuration.
"""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROUTE_ROOT = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\route\zhanshi")
DEFAULT_CLEAN_ROOT = Path(r"C:\Users\LD\Desktop\摸金工具\nightmare_maps\clean_template")
FLOORS = ("b1", "1st", "2nd")
FLOOR_FILE_STEMS = {
    "b1": ("\u8d1f\u4e00\u697c", "f-1", "b1"),
    "1st": ("\u96f7\u540c\u56fe1\u697c", "1\u697c", "f1", "1f"),
    "2nd": ("\u96f7\u540c\u56fe2\u697c", "2\u697c", "f2", "2f"),
}


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"unable to read image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise RuntimeError(f"unable to encode image: {path}")
    encoded.tofile(str(path))


def clean_template_path(clean_root: Path, layout: int, floor: str) -> Path:
    source_layout = "14_TBD" if layout == 13 else str(layout)
    folder = clean_root / source_layout
    if not folder.is_dir():
        raise FileNotFoundError(f"clean-template directory is missing: {folder}")
    wanted = {stem.lower() for stem in FLOOR_FILE_STEMS[floor]}
    candidates = [
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.stem.lower() in wanted
    ]
    if len(candidates) != 1:
        raise FileNotFoundError(f"unable to resolve {layout}/{floor} clean template in {folder}")
    return candidates[0]


def structure_mask(image: np.ndarray, *, threshold: int) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, threshold, 255)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def make_features(image: np.ndarray, mask: np.ndarray) -> tuple[list[cv2.KeyPoint], np.ndarray]:
    sift = cv2.SIFT_create(nfeatures=9000, contrastThreshold=0.009, edgeThreshold=12)
    keypoints, descriptors = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask)
    if descriptors is None or len(keypoints) < 12:
        raise RuntimeError("not enough structure features")
    return keypoints, descriptors


def mutual_matches(
    source_keypoints: list[cv2.KeyPoint],
    source_descriptors: np.ndarray,
    route_keypoints: list[cv2.KeyPoint],
    route_descriptors: np.ndarray,
    *,
    ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    index = dict(algorithm=1, trees=5)
    search = dict(checks=96)
    forward = cv2.FlannBasedMatcher(index, search).knnMatch(source_descriptors, route_descriptors, k=2)
    reverse = cv2.FlannBasedMatcher(index, search).knnMatch(route_descriptors, source_descriptors, k=2)
    accepted_forward = {item.queryIdx: item for item, runner_up in forward if item.distance < ratio * runner_up.distance}
    accepted_reverse = {item.queryIdx: item for item, runner_up in reverse if item.distance < ratio * runner_up.distance}
    mutual = [
        item
        for source_index, item in accepted_forward.items()
        if item.trainIdx in accepted_reverse and accepted_reverse[item.trainIdx].trainIdx == source_index
    ]
    if len(mutual) < 8:
        raise RuntimeError(f"only {len(mutual)} mutual structure matches")
    source = np.float64([source_keypoints[item.queryIdx].pt for item in mutual])
    target = np.float64([route_keypoints[item.trainIdx].pt for item in mutual])
    return source, target


def predict(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:, :2].T + matrix[:, 2]


def fit_affine(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    design = np.column_stack((source, np.ones(len(source), dtype=np.float64)))
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    return coefficients.T


def select_distributed_inliers(
    source: np.ndarray,
    target: np.ndarray,
    matrix: np.ndarray,
    source_size: tuple[int, int],
    *,
    limit: int = 12,
) -> np.ndarray:
    """Pick reliable pairs over occupied source-image cells, not black canvas."""
    source_w, source_h = source_size
    residual = np.linalg.norm(predict(matrix, source) - target, axis=1)
    ranks = np.argsort(residual)
    selected: list[int] = []
    occupied: set[tuple[int, int]] = set()
    for index in ranks:
        point = source[index]
        cell = (min(3, int(point[0] * 4 / max(1, source_w))), min(3, int(point[1] * 4 / max(1, source_h))))
        if cell in occupied:
            continue
        if any(np.linalg.norm(point - source[other]) < max(85.0, min(source_w, source_h) * 0.07) for other in selected):
            continue
        selected.append(int(index))
        occupied.add(cell)
        if len(selected) >= limit:
            return np.asarray(selected, dtype=np.int32)
    for index in ranks:
        if int(index) in selected:
            continue
        point = source[index]
        if any(np.linalg.norm(point - source[other]) < max(55.0, min(source_w, source_h) * 0.045) for other in selected):
            continue
        selected.append(int(index))
        if len(selected) >= limit:
            break
    return np.asarray(selected, dtype=np.int32)


def calibrate(
    source_image: np.ndarray,
    route_image: np.ndarray,
    route_features: tuple[list[cv2.KeyPoint], np.ndarray],
    *,
    ratio: float,
    ransac_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    source_mask = structure_mask(source_image, threshold=20)
    source_keypoints, source_descriptors = make_features(source_image, source_mask)
    route_keypoints, route_descriptors = route_features
    source, target = mutual_matches(
        source_keypoints, source_descriptors, route_keypoints, route_descriptors, ratio=ratio
    )
    preliminary, inlier_mask = cv2.estimateAffine2D(
        source.astype(np.float32),
        target.astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_threshold,
        maxIters=30000,
        confidence=0.999,
        refineIters=30,
    )
    if preliminary is None or inlier_mask is None:
        raise RuntimeError("RANSAC affine fit failed")
    keep = inlier_mask.ravel().astype(bool)
    source, target = source[keep], target[keep]
    if len(source) < 8:
        raise RuntimeError(f"only {len(source)} RANSAC inlier pairs")
    matrix = fit_affine(source, target)
    for _ in range(3):
        residual = np.linalg.norm(predict(matrix, source) - target, axis=1)
        median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median)))
        limit = max(1.5, min(ransac_threshold, median + 3.5 * 1.4826 * mad))
        trimmed = residual <= limit
        if int(trimmed.sum()) < 8 or bool(trimmed.all()):
            break
        source, target = source[trimmed], target[trimmed]
        matrix = fit_affine(source, target)
    residual = np.linalg.norm(predict(matrix, source) - target, axis=1)
    source_h, source_w = source_image.shape[:2]
    span = np.ptp(source, axis=0)
    hull = cv2.convexHull(source.astype(np.float32))
    metrics = {
        "source_feature_count": len(source_keypoints),
        "route_feature_count": len(route_keypoints),
        "inlier_pair_count": int(len(source)),
        "source_span_fraction": [float(span[0] / source_w), float(span[1] / source_h)],
        "source_hull_fraction": float(cv2.contourArea(hull) / max(1.0, source_w * source_h)),
        "rms_px": float(np.sqrt(np.mean(residual**2))),
        "median_px": float(np.median(residual)),
        "max_px": float(np.max(residual)),
    }
    if metrics["source_span_fraction"][0] < 0.23 or metrics["source_span_fraction"][1] < 0.23:
        raise RuntimeError(f"inliers do not cover enough template structure: {metrics['source_span_fraction']}")
    return matrix, source, target, metrics


def resized(image: np.ndarray, width: int) -> tuple[np.ndarray, float]:
    factor = width / image.shape[1]
    return cv2.resize(image, (width, max(1, round(image.shape[0] * factor))), interpolation=cv2.INTER_AREA), factor


def annotate(image: np.ndarray, points: np.ndarray, factor: float, color: tuple[int, int, int]) -> None:
    for number, point in enumerate(points, 1):
        x, y = int(round(point[0] * factor)), int(round(point[1] * factor))
        cv2.circle(image, (x, y), 8, (8, 8, 8), -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), 6, color, 2, cv2.LINE_AA)
        cv2.putText(image, str(number), (x + 9, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def make_pair_review(source: np.ndarray, route: np.ndarray, source_points: np.ndarray, route_points: np.ndarray) -> np.ndarray:
    source_view, source_factor = resized(source, 900)
    route_view, route_factor = resized(route, 900)
    annotate(source_view, source_points, source_factor, (70, 230, 255))
    annotate(route_view, route_points, route_factor, (70, 230, 255))
    height = max(source_view.shape[0], route_view.shape[0])
    header = np.full((52, 1830, 3), (26, 29, 34), dtype=np.uint8)
    cv2.putText(header, "CLEAN TEMPLATE: distributed point pairs", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(header, "COMBINED ROUTE MAP: matching points", (958, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)
    body = np.full((height, 1830, 3), (8, 8, 8), dtype=np.uint8)
    body[:source_view.shape[0], :900] = source_view
    body[:route_view.shape[0], 930:1830] = route_view
    return np.vstack((header, body))


def make_overlay_review(source: np.ndarray, route: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    warped = cv2.warpAffine(source, matrix.astype(np.float32), (route.shape[1], route.shape[0]))
    source_mask = cv2.warpAffine(structure_mask(source, threshold=20), matrix.astype(np.float32), (route.shape[1], route.shape[0]))
    overlay = route.copy()
    covered = source_mask > 0
    overlay[covered] = cv2.addWeighted(route[covered], 0.50, warped[covered], 0.50, 0.0)
    route_view, _ = resized(route, 900)
    overlay_view, _ = resized(overlay, 900)
    height = max(route_view.shape[0], overlay_view.shape[0])
    header = np.full((52, 1830, 3), (26, 29, 34), dtype=np.uint8)
    cv2.putText(header, "ORIGINAL ROUTE MAP", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(header, "WARPED CLEAN TEMPLATE 50 / 50 OVERLAY", (928, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (240, 240, 240), 2, cv2.LINE_AA)
    body = np.full((height, 1830, 3), (8, 8, 8), dtype=np.uint8)
    body[:route_view.shape[0], :900] = route_view
    body[:overlay_view.shape[0], 930:1830] = overlay_view
    return np.vstack((header, body))


def write_review_html(output_dir: Path, entries: list[dict[str, Any]]) -> Path:
    payload = json.dumps(entries, ensure_ascii=False)
    page = f"""<!doctype html><html lang=\"zh-CN\"><meta charset=\"utf-8\"><title>噩梦路线图仿射对齐检查</title>
<style>body{{margin:0;background:#15171b;color:#eee;font-family:Segoe UI,Microsoft YaHei,sans-serif}}header{{position:sticky;top:0;padding:12px 16px;background:#22262d;z-index:2}}button,select{{font-size:16px;padding:6px 10px;margin-right:8px}}main{{padding:12px}}img{{max-width:100%;display:block;margin:12px auto;border:1px solid #555}}#status{{color:#d7dde7}}</style>
<header><button onclick=\"move(-1)\">上一张</button><button onclick=\"move(1)\">下一张</button><select id=\"maps\" onchange=\"show(this.selectedIndex)\"></select><span id=\"status\"></span></header>
<main><img id=\"pairs\"><img id=\"overlay\"></main><script>const rows={payload};let i=0;const sel=document.getElementById('maps');rows.forEach((r,n)=>{{const o=document.createElement('option');o.textContent=r.map_id;sel.appendChild(o)}});function show(n){{i=(n+rows.length)%rows.length;sel.selectedIndex=i;const r=rows[i];document.getElementById('pairs').src=r.pairs;document.getElementById('overlay').src=r.overlay;document.getElementById('status').textContent=`${{i+1}}/${{rows.length}}  点对=${{r.pairs_count}}  RMS=${{r.rms.toFixed(2)}}px  覆盖=${{r.span.map(v=>(v*100).toFixed(0)+'%').join(' x ')}}`;}}function move(d){{show(i+d)}}document.addEventListener('keydown',e=>{{if(e.key==='ArrowLeft')move(-1);if(e.key==='ArrowRight')move(1)}});show(0);</script></html>"""
    path = output_dir / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Create review-only nightmare template-to-route affine candidates.")
    parser.add_argument("--route-root", default=str(DEFAULT_ROUTE_ROOT))
    parser.add_argument("--clean-root", default=str(DEFAULT_CLEAN_ROOT))
    parser.add_argument("--output", default=str(ROOT / "config" / "nightmare_zhanshi_route_map_affines_candidates.json"))
    parser.add_argument("--review-dir", default=str(ROOT / "assets" / "debug" / "nightmare_zhanshi_route_affine_review"))
    parser.add_argument("--ratio", type=float, default=0.70)
    parser.add_argument("--ransac-threshold", type=float, default=5.0)
    args = parser.parse_args()
    route_root, clean_root = Path(args.route_root), Path(args.clean_root)
    review_dir = Path(args.review_dir)
    review_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, Any] = {}
    review_rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for layout in range(1, 14):
        route_path = route_root / f"{layout}.jpg"
        try:
            route_image = read_image(route_path)
            route_features = make_features(route_image, structure_mask(route_image, threshold=24))
        except Exception as exc:
            failures.append({"layout": str(layout), "floor": "all", "error": str(exc)})
            continue
        for floor in FLOORS:
            map_id = f"nightmare_{layout:02d}_{floor}"
            try:
                template_path = clean_template_path(clean_root, layout, floor)
                template = read_image(template_path)
                matrix, source_points, route_points, metrics = calibrate(
                    template, route_image, route_features, ratio=args.ratio, ransac_threshold=args.ransac_threshold
                )
                selected = select_distributed_inliers(
                    source_points, route_points, matrix, (template.shape[1], template.shape[0])
                )
                if len(selected) < 6:
                    raise RuntimeError("unable to retain six distributed point pairs")
                selected_source, selected_route = source_points[selected], route_points[selected]
                pair_path = review_dir / f"{map_id}_points.png"
                overlay_path = review_dir / f"{map_id}_overlay.png"
                write_image(pair_path, make_pair_review(template, route_image, selected_source, selected_route))
                write_image(overlay_path, make_overlay_review(template, route_image, matrix))
                records[map_id] = {
                    "route_image": str(route_path),
                    "template_image": str(template_path),
                    "matrix": matrix.tolist(),
                    "template_points": selected_source.tolist(),
                    "route_points": selected_route.tolist(),
                    "source": "nightmare_zhanshi_auto_sift_ransac_distributed_points",
                    "metrics": metrics,
                }
                review_rows.append({
                    "map_id": map_id,
                    "pairs": pair_path.name,
                    "overlay": overlay_path.name,
                    "pairs_count": int(len(selected)),
                    "rms": metrics["rms_px"],
                    "span": metrics["source_span_fraction"],
                })
                print(f"{map_id}: pairs={len(selected)} rms={metrics['rms_px']:.2f}px span={metrics['source_span_fraction']}")
            except Exception as exc:
                failures.append({"layout": str(layout), "floor": floor, "error": str(exc)})
                print(f"{map_id}: FAILED: {exc}")
    review_rows.sort(key=lambda row: row["map_id"])
    payload = {
        "version": 1,
        "description": "Review-only nightmare clean-template to Zhanshi combined-route affine candidates; not loaded by runtime.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "maps": records,
        "failures": failures,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    review_path = write_review_html(review_dir, review_rows)
    print(f"Candidates: {output_path}")
    print(f"Review: {review_path}")
    print(f"Succeeded: {len(records)} Failed: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
