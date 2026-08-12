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


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise RuntimeError(f"JSON root must be an object: {path}")
    return data


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def find_image(directory: Path, map_id: str) -> Path | None:
    for extension in (".jpg", ".png", ".jpeg"):
        path = directory / f"{map_id}{extension}"
        if path.exists():
            return path
    candidates = sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".png", ".jpeg"}
        and path.stem.startswith(f"{map_id}(")
        and path.stem.endswith(")")
    )
    return candidates[0] if candidates else None


def imread(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unable to read image: {path}")
    return image


def imwrite(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise RuntimeError(f"Unable to encode image: {path}")
    encoded.tofile(str(path))


def affine_predict(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:, :2].T + matrix[:, 2]


def affine_fit_least_squares(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    design = np.column_stack([source, np.ones(len(source), dtype=np.float64)])
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    return coefficients.T


def error_metrics(matrix: np.ndarray, source: np.ndarray, target: np.ndarray) -> dict[str, float]:
    errors = np.linalg.norm(affine_predict(matrix, source) - target, axis=1)
    return {
        "mean_px": float(np.mean(errors)),
        "rms_px": float(np.sqrt(np.mean(errors**2))),
        "median_px": float(np.median(errors)),
        "p95_px": float(np.percentile(errors, 95)),
        "max_px": float(np.max(errors)),
    }


def current_matrix(config: dict[str, Any], map_id: str) -> np.ndarray | None:
    overrides = config.get("new_layout_route_map_affine_overrides")
    item = overrides.get(map_id) if isinstance(overrides, dict) else None
    if not isinstance(item, dict):
        return None
    try:
        matrix = np.asarray(item.get("matrix"), dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return matrix if matrix.shape == (2, 3) and np.isfinite(matrix).all() else None


def deduplicate_pairs(source: np.ndarray, target: np.ndarray, indices: np.ndarray, radius: float = 8.0) -> np.ndarray:
    selected: list[int] = []
    for raw_index in indices:
        index = int(raw_index)
        if all(
            np.linalg.norm(source[index] - source[other]) > radius
            and np.linalg.norm(target[index] - target[other]) > radius
            for other in selected
        ):
            selected.append(index)
    return np.asarray(selected, dtype=np.int32)


def cross_validation_metrics(source: np.ndarray, target: np.ndarray, seed: int) -> dict[str, float]:
    if len(source) < 10:
        return {}
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(source))
    folds = np.array_split(order, min(5, len(source) // 3))
    errors: list[np.ndarray] = []
    for validation in folds:
        training = np.setdiff1d(order, validation, assume_unique=True)
        if len(training) < 3 or len(validation) == 0:
            continue
        matrix = affine_fit_least_squares(source[training], target[training])
        errors.append(np.linalg.norm(affine_predict(matrix, source[validation]) - target[validation], axis=1))
    if not errors:
        return {}
    values = np.concatenate(errors)
    return {
        "rms_px": float(np.sqrt(np.mean(values**2))),
        "median_px": float(np.median(values)),
        "p95_px": float(np.percentile(values, 95)),
        "max_px": float(np.max(values)),
    }


def calibrate_pair(
    source_image: np.ndarray,
    route_image: np.ndarray,
    *,
    seed: int,
    ratio_threshold: float,
    ransac_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.02, edgeThreshold=12)
    source_keypoints, source_descriptors = sift.detectAndCompute(
        cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY), None
    )
    route_keypoints, route_descriptors = sift.detectAndCompute(
        cv2.cvtColor(route_image, cv2.COLOR_BGR2GRAY), None
    )
    if source_descriptors is None or route_descriptors is None:
        raise RuntimeError("SIFT did not find enough descriptors")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(source_descriptors, route_descriptors, k=2)
    reverse = matcher.knnMatch(route_descriptors, source_descriptors, k=2)
    accepted_forward = {
        match.queryIdx: match
        for match, second in forward
        if match.distance < ratio_threshold * second.distance
    }
    accepted_reverse = {
        match.queryIdx: match
        for match, second in reverse
        if match.distance < ratio_threshold * second.distance
    }
    mutual = [
        match
        for query_index, match in accepted_forward.items()
        if match.trainIdx in accepted_reverse
        and accepted_reverse[match.trainIdx].trainIdx == query_index
    ]
    if len(mutual) < 8:
        raise RuntimeError(f"Only {len(mutual)} mutual feature pairs")

    source = np.float64([source_keypoints[match.queryIdx].pt for match in mutual])
    target = np.float64([route_keypoints[match.trainIdx].pt for match in mutual])
    preliminary, mask = cv2.estimateAffine2D(
        source.astype(np.float32),
        target.astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_threshold,
        maxIters=10000,
        confidence=0.999,
        refineIters=20,
    )
    if preliminary is None or mask is None:
        raise RuntimeError("RANSAC affine fit failed")
    unique_indices = deduplicate_pairs(source, target, np.flatnonzero(mask.ravel().astype(bool)))
    if len(unique_indices) < 6:
        raise RuntimeError(f"Only {len(unique_indices)} unique inlier pairs")

    selected_source = source[unique_indices]
    selected_target = target[unique_indices]
    keep = np.ones(len(selected_source), dtype=bool)
    for _ in range(4):
        candidate = affine_fit_least_squares(selected_source[keep], selected_target[keep])
        residuals = np.linalg.norm(affine_predict(candidate, selected_source) - selected_target, axis=1)
        median = float(np.median(residuals[keep]))
        mad = float(np.median(np.abs(residuals[keep] - median)))
        robust_limit = min(ransac_threshold, max(1.5, median + 3.0 * 1.4826 * mad))
        updated = residuals <= robust_limit
        if int(updated.sum()) < 6 or np.array_equal(updated, keep):
            break
        keep = updated
    selected_source = selected_source[keep]
    selected_target = selected_target[keep]
    matrix = affine_fit_least_squares(selected_source, selected_target)

    source_h, source_w = source_image.shape[:2]
    hull = cv2.convexHull(selected_source.astype(np.float32))
    hull_fraction = float(cv2.contourArea(hull) / max(1.0, source_w * source_h))
    span = np.ptp(selected_source, axis=0)
    metrics: dict[str, Any] = {
        "detected_source_features": len(source_keypoints),
        "detected_route_features": len(route_keypoints),
        "mutual_pairs": len(mutual),
        "calibration_pairs": len(selected_source),
        "source_span_fraction": [float(span[0] / source_w), float(span[1] / source_h)],
        "source_hull_fraction": hull_fraction,
        "fit": error_metrics(matrix, selected_source, selected_target),
        "cross_validation": cross_validation_metrics(selected_source, selected_target, seed),
    }
    return matrix, selected_source, selected_target, metrics


def crop_zoom(image: np.ndarray, point: np.ndarray, *, half_size: int = 55, output_size: int = 150) -> np.ndarray:
    x, y = float(point[0]), float(point[1])
    x0, y0 = int(round(x - half_size)), int(round(y - half_size))
    x1, y1 = x0 + 2 * half_size, y0 + 2 * half_size
    crop = np.zeros((2 * half_size, 2 * half_size, 3), dtype=np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(image.shape[1], x1), min(image.shape[0], y1)
    if sx1 > sx0 and sy1 > sy0:
        crop[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = image[sy0:sy1, sx0:sx1]
    return cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_CUBIC)


def review_indices(source: np.ndarray, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if len(source) <= count:
        return np.arange(len(source), dtype=np.int32)
    return np.sort(rng.choice(len(source), size=count, replace=False))


def make_zoom_review(
    source_image: np.ndarray,
    route_image: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    matrix: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    patch_size = 150
    columns = 3
    rows = int(np.ceil(len(indices) / columns))
    cell_width = patch_size * 2 + 34
    cell_height = patch_size + 54
    canvas = np.full((rows * cell_height, columns * cell_width, 3), (20, 22, 26), dtype=np.uint8)
    predicted = affine_predict(matrix, source)
    for display_index, pair_index in enumerate(indices):
        row, column = divmod(display_index, columns)
        origin_x, origin_y = column * cell_width, row * cell_height
        left = crop_zoom(source_image, source[pair_index])
        right = crop_zoom(route_image, target[pair_index])
        canvas[origin_y + 38 : origin_y + 38 + patch_size, origin_x : origin_x + patch_size] = left
        route_x = origin_x + patch_size + 18
        canvas[origin_y + 38 : origin_y + 38 + patch_size, route_x : route_x + patch_size] = right
        error = float(np.linalg.norm(predicted[pair_index] - target[pair_index]))
        cv2.putText(
            canvas,
            f"#{display_index + 1}  error={error:.3f}px",
            (origin_x + 4, origin_y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        for label, center_x in (("T", origin_x + patch_size // 2), ("R", route_x + patch_size // 2)):
            center_y = origin_y + 38 + patch_size // 2
            cv2.putText(canvas, label, (center_x - patch_size // 2 + 5, origin_y + 53), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.line(canvas, (center_x - 12, center_y), (center_x + 12, center_y), (0, 255, 255), 1, cv2.LINE_AA)
            cv2.line(canvas, (center_x, center_y - 12), (center_x, center_y + 12), (0, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(canvas, (center_x, center_y), 5, (0, 0, 255), 1, cv2.LINE_AA)
    return canvas


def make_full_review(
    source_image: np.ndarray,
    route_image: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    header, gap = 54, 36
    height = max(source_image.shape[0], route_image.shape[0])
    width = source_image.shape[1] + gap + route_image.shape[1]
    canvas = np.full((height + header, width, 3), (20, 22, 26), dtype=np.uint8)
    canvas[header : header + source_image.shape[0], : source_image.shape[1]] = source_image
    route_offset = source_image.shape[1] + gap
    canvas[header : header + route_image.shape[0], route_offset : route_offset + route_image.shape[1]] = route_image
    cv2.putText(canvas, "CLEAN TEMPLATE", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "ROUTE MAP", (route_offset + 18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    colors = [
        (64, 220, 255), (255, 160, 64), (96, 255, 128), (255, 96, 180),
        (180, 128, 255), (80, 190, 255), (255, 220, 80), (80, 255, 220),
        (255, 110, 110), (170, 255, 80), (255, 150, 220), (150, 190, 255),
    ]
    for display_index, pair_index in enumerate(indices):
        color = colors[display_index % len(colors)]
        left = (int(round(source[pair_index, 0])), int(round(source[pair_index, 1] + header)))
        right = (int(round(target[pair_index, 0] + route_offset)), int(round(target[pair_index, 1] + header)))
        cv2.line(canvas, left, right, color, 1, cv2.LINE_AA)
        for point in (left, right):
            cv2.circle(canvas, point, 9, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, point, 7, color, 2, cv2.LINE_AA)
            cv2.putText(canvas, str(display_index + 1), (point[0] + 10, point[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(canvas, str(display_index + 1), (point[0] + 10, point[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    return canvas


def make_review_html(review_dir: Path, results: list[dict[str, Any]]) -> Path:
    compact = [
        {
            "map_id": item["map_id"],
            "zoom": Path(item["review_zoom"]).name,
            "full": Path(item["review_full"]).name,
            "pairs": item["metrics"]["calibration_pairs"],
            "rms": item["metrics"]["fit"]["rms_px"],
            "cv_rms": item["metrics"]["cross_validation"].get("rms_px"),
            "current_rms": item.get("current_metrics", {}).get("rms_px"),
        }
        for item in results
    ]
    payload = json.dumps(compact, ensure_ascii=False)
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>模板→路线图 自动点对标定检查</title>
<style>
body{{font-family:Segoe UI,Microsoft YaHei,sans-serif;background:#15171b;color:#eee;margin:0}}header{{position:sticky;top:0;background:#202329;padding:12px 18px;z-index:2;box-shadow:0 2px 8px #0008}}button,select{{font-size:16px;margin-right:8px;padding:6px 10px}}#status{{margin-left:10px}}main{{padding:16px}}img{{display:block;max-width:100%;height:auto;margin:12px auto;border:1px solid #444}}.hint{{color:#bbb}}
</style></head><body><header><button onclick="step(-1)">上一图</button><button onclick="step(1)">下一图</button><select id="maps" onchange="show(this.selectedIndex)"></select><span id="status"></span></header>
<main><div class="hint">T=干净模板，R=路线图；十字中心为点坐标。候选矩阵尚未写入运行配置。</div><img id="zoom"><img id="full"></main>
<script>const items={payload};let index=0;const select=document.getElementById('maps');items.forEach((x,i)=>{{const o=document.createElement('option');o.textContent=x.map_id;select.appendChild(o)}});function show(i){{index=(i+items.length)%items.length;select.selectedIndex=index;const x=items[index];document.getElementById('zoom').src=x.zoom;document.getElementById('full').src=x.full;document.getElementById('status').textContent=`${{index+1}}/${{items.length}}  ${{x.map_id}}  点对=${{x.pairs}}  拟合RMS=${{x.rms.toFixed(3)}}px  交叉验证RMS=${{x.cv_rms===null?'--':x.cv_rms.toFixed(3)}}px  旧矩阵RMS=${{x.current_rms===null?'--':x.current_rms.toFixed(3)}}px`;}}function step(d){{show(index+d)}}document.addEventListener('keydown',e=>{{if(e.key==='ArrowLeft')step(-1);if(e.key==='ArrowRight')step(1)}});show(0);</script></body></html>"""
    output = review_dir / "index.html"
    output.write_text(page, encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Automatically propose per-map clean-template to route-map affine transforms.")
    parser.add_argument("--config", default=str(ROOT / "config" / "config.json"))
    parser.add_argument("--output", default=str(ROOT / "assets" / "calibration" / "auto_template_to_route_affine_candidates.json"))
    parser.add_argument("--review-dir", default=str(ROOT / "assets" / "debug" / "template_route_affine_auto_review"))
    parser.add_argument("--map-ids", default="", help="Comma-separated map ids; empty means every available map.")
    parser.add_argument("--sample-count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--ratio-threshold", type=float, default=0.72)
    parser.add_argument("--ransac-threshold", type=float, default=2.5)
    args = parser.parse_args()

    config_path = Path(args.config)
    config = read_json(config_path)
    first_dir = resolve_path(str(config["floor_template_maps_dir"]))
    second_dir = resolve_path(str(config["second_floor_template_maps_dir"]))
    route_dir = resolve_path(str(config["route_template_maps_dir"]))
    output_path = Path(args.output)
    review_dir = Path(args.review_dir)
    review_dir.mkdir(parents=True, exist_ok=True)

    if args.map_ids.strip():
        map_ids = [item.strip() for item in args.map_ids.split(",") if item.strip()]
    else:
        map_ids = sorted(path.stem for path in route_dir.iterdir() if path.suffix.lower() in {".jpg", ".png", ".jpeg"})
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for index, map_id in enumerate(map_ids, 1):
        try:
            template_dir = second_dir if map_id.endswith("_2nd") else first_dir
            source_path = find_image(template_dir, map_id)
            route_path = find_image(route_dir, map_id)
            if source_path is None or route_path is None:
                raise FileNotFoundError("template or route image is missing")
            source_image, route_image = imread(source_path), imread(route_path)
            matrix, source_points, route_points, metrics = calibrate_pair(
                source_image,
                route_image,
                seed=args.seed + index,
                ratio_threshold=args.ratio_threshold,
                ransac_threshold=args.ransac_threshold,
            )
            existing = current_matrix(config, map_id)
            current_metrics = error_metrics(existing, source_points, route_points) if existing is not None else {}
            indices = review_indices(source_points, args.sample_count, args.seed + index)
            zoom_path = review_dir / f"{map_id}_zoom.png"
            full_path = review_dir / f"{map_id}_full.png"
            imwrite(zoom_path, make_zoom_review(source_image, route_image, source_points, route_points, matrix, indices))
            imwrite(full_path, make_full_review(source_image, route_image, source_points, route_points, indices))
            result = {
                "map_id": map_id,
                "type": "affine_2x3",
                "matrix": matrix.tolist(),
                "source_template": str(source_path),
                "route_map": str(route_path),
                "source_size": [source_image.shape[1], source_image.shape[0]],
                "route_size": [route_image.shape[1], route_image.shape[0]],
                "source_points": source_points.tolist(),
                "route_points": route_points.tolist(),
                "metrics": metrics,
                "current_matrix": existing.tolist() if existing is not None else None,
                "current_metrics": current_metrics,
                "review_pair_indices": indices.tolist(),
                "review_zoom": str(zoom_path),
                "review_full": str(full_path),
            }
            results.append(result)
            print(
                f"[{index:02d}/{len(map_ids):02d}] {map_id}: pairs={len(source_points)} "
                f"rms={metrics['fit']['rms_px']:.3f}px cv={metrics['cross_validation'].get('rms_px', float('nan')):.3f}px "
                f"old={current_metrics.get('rms_px', float('nan')):.3f}px"
            )
        except Exception as error:
            failures.append({"map_id": map_id, "error": str(error)})
            print(f"[{index:02d}/{len(map_ids):02d}] {map_id}: FAILED: {error}")

    payload = {
        "version": 1,
        "description": "Candidate per-map affine transforms from clean localization templates to route maps. Not applied to runtime config.",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": {
            "features": "SIFT",
            "matching": "bidirectional Lowe-ratio mutual matches",
            "ratio_threshold": args.ratio_threshold,
            "ransac_threshold_px": args.ransac_threshold,
            "duplicate_radius_px": 8.0,
            "fit": "full 2x3 affine least squares after RANSAC and robust residual trimming",
        },
        "transforms": {item["map_id"]: item for item in results},
        "failures": failures,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    review_html = make_review_html(review_dir, results)
    print(f"Candidates: {output_path}")
    print(f"Review: {review_html}")
    print(f"Succeeded: {len(results)}  Failed: {len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
