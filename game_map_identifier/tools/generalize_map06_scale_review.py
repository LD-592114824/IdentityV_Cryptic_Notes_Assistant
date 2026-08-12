"""Apply one fitted map_06 scale to multiple captured ROIs and render review."""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np

PACKAGE = Path(r"C:\Users\LD\Desktop\摸金工具\IdentityV_Cryptic_Notes_Assistant_V4.2")
ROOT = PACKAGE / "assets" / "debug" / "semantic_cv_location"
OUT = PACKAGE / "assets" / "debug" / "map_06_scale_generalization_review"
TEMPLATES = {
    "map_06_1st": PACKAGE / "data" / "templates" / "first_floor" / "map_06_1st.png",
    "map_06_2nd": PACKAGE / "data" / "templates" / "second_floor" / "map_06_2nd.png",
}


def read(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def pairs(roi, template):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mask = (gray > 18).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    sift = cv2.SIFT_create(nfeatures=10000, contrastThreshold=0.008, edgeThreshold=8)
    sk, sd = sift.detectAndCompute(gray, mask)
    tk, td = sift.detectAndCompute(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), None)
    if sd is None or td is None:
        return None
    raw = cv2.BFMatcher().knnMatch(sd, td, k=2)
    good = [a for a, b in raw if a.distance < 0.74 * b.distance]
    if len(good) < 8:
        return None
    src = np.float32([sk[m.queryIdx].pt for m in good])
    dst = np.float32([tk[m.trainIdx].pt for m in good])
    affine, inliers = cv2.estimateAffinePartial2D(src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2), method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=25000, confidence=0.999)
    if affine is None or inliers is None or int(inliers.sum()) < 6:
        return None
    keep = inliers.ravel().astype(bool)
    return src[keep], dst[keep]


def shared_scale(all_pairs):
    candidates = []
    for src, dst in all_pairs:
        xs = src - src.mean(axis=0)
        ys = dst - dst.mean(axis=0)
        denom = float(np.sum(xs * xs))
        if denom > 1e-6:
            candidates.append(float(np.sum(xs * ys) / denom))
    # A few partial views can still produce a plausible-looking false match.
    # The robust floor scale is the median of per-ROI fits, restricted to map-like values.
    plausible = [value for value in candidates if 0.50 <= value <= 0.80]
    if not plausible:
        plausible = candidates
    return float(np.median(plausible))


def fixed_transform(src, dst, scale):
    translation = np.median(dst - scale * src, axis=0)
    matrix = np.float32([[scale, 0, translation[0]], [0, scale, translation[1]]])
    residual = np.linalg.norm(src * scale + translation - dst, axis=1)
    return matrix, residual


def valid_mask(roi, matrix, size):
    mask = (cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) > 15).astype(np.uint8) * 255
    return cv2.warpAffine(mask, matrix, size, flags=cv2.INTER_NEAREST) > 0


def checker(template, warped, valid, tile=75):
    out = template.copy()
    for y in range(0, out.shape[0], tile):
        for x in range(0, out.shape[1], tile):
            if (x // tile + y // tile) % 2:
                v = valid[y:y + tile, x:x + tile]
                block = out[y:y + tile, x:x + tile]
                block_roi = warped[y:y + tile, x:x + tile]
                block[v] = block_roi[v]
    return out


def edge(template, warped, valid):
    te = cv2.Canny(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), 50, 150)
    re = cv2.Canny(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), 50, 150)
    out = np.zeros((*te.shape, 3), np.uint8)
    out[te > 0] = (0, 0, 255)
    out[re > 0] = (255, 255, 0)
    out[(te > 0) & (re > 0)] = (255, 255, 255)
    out[~valid] = (0, 0, 0)
    return out


def row_panels(template, roi, matrix):
    size = (template.shape[1], template.shape[0])
    warped = cv2.warpAffine(roi, matrix, size, flags=cv2.INTER_LINEAR)
    valid = valid_mask(roi, matrix, size)
    mixed = cv2.addWeighted(template, .5, warped, .5, 0)
    overlay = template.copy(); overlay[valid] = mixed[valid]
    panels = [template, overlay, checker(template, warped, valid), edge(template, warped, valid)]
    return [cv2.resize(p, (270, 270), interpolation=cv2.INTER_AREA) for p in panels]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_summaries = {}
    floor_rows = {}
    for map_id, template_path in TEMPLATES.items():
        template = read(template_path)
        candidates = []
        for d in sorted(ROOT.glob(f"*_{map_id}")):
            result_path = d / "result.json"
            roi_path = d / "input_roi.png"
            if not result_path.is_file() or not roi_path.is_file():
                continue
            result = json.loads(result_path.read_text(encoding="utf-8-sig"))
            bbox = result.get("observation_bbox") or [0, 0, 0, 0]
            if len(bbox) < 4 or int(bbox[2]) * int(bbox[3]) < 90000:
                continue
            roi = read(roi_path)
            fitted = pairs(roi, template)
            if fitted is not None:
                candidates.append((d.name, roi_path, roi, fitted, bbox))
        if not candidates:
            raise RuntimeError(f"no structural matches for {map_id}")
        scale = shared_scale([item[3] for item in candidates])
        rows = []
        for name, roi_path, roi, (src, dst), bbox in candidates:
            matrix, residual = fixed_transform(src, dst, scale)
            summary = {"map_id": map_id, "sample": name, "roi_path": str(roi_path), "scale_shared": scale, "matrix_roi_to_template": matrix.tolist(), "point_pair_count": int(len(src)), "point_rms_px": float(np.sqrt(np.mean(residual ** 2))), "point_median_error_px": float(np.median(residual)), "point_max_error_px": float(np.max(residual)), "observation_bbox": bbox}
            rows.append(summary)
            all_summaries[f"{map_id}/{name}"] = summary
            panels = row_panels(template, roi, matrix)
            rows.append((name, panels, summary))
        floor_rows[map_id] = (scale, rows)
    # Render a compact dark report with one row per ROI.
    pw, meta, head = 270, 170, 88
    blocks = []
    for map_id, (scale, entries) in floor_rows.items():
        valid_entries = [e for e in entries if isinstance(e, tuple)]
        block = np.full((head + len(valid_entries) * (pw + 42), meta + pw * 4, 3), (20, 12, 8), np.uint8)
        cv2.putText(block, f"{map_id} - fixed-scale generalization review", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, .58, (245,245,245), 2, cv2.LINE_AA)
        cv2.putText(block, f"same fitted scale={scale:.9f} applied to {len(valid_entries)} ROIs | per-ROI translation only", (16, 59), cv2.FONT_HERSHEY_SIMPLEX, .39, (210,190,175), 1, cv2.LINE_AA)
        for i, label in enumerate(("CLEAN TEMPLATE", "50 / 50 OVERLAY", "CHECKERBOARD", "EDGE CHECK")):
            cv2.putText(block, label, (meta + i*pw + 10, 80), cv2.FONT_HERSHEY_SIMPLEX, .39, (235,235,235), 1, cv2.LINE_AA)
        y = head
        for name, panels, summary in valid_entries:
            cv2.putText(block, name[:22], (10, y + 20), cv2.FONT_HERSHEY_SIMPLEX, .31, (235,220,200), 1, cv2.LINE_AA)
            cv2.putText(block, f"pairs {summary['point_pair_count']}", (10, y + 42), cv2.FONT_HERSHEY_SIMPLEX, .31, (190,170,155), 1, cv2.LINE_AA)
            cv2.putText(block, f"RMS {summary['point_rms_px']:.2f}px", (10, y + 62), cv2.FONT_HERSHEY_SIMPLEX, .31, (190,170,155), 1, cv2.LINE_AA)
            for i, panel in enumerate(panels): block[y:y+pw, meta+i*pw:meta+(i+1)*pw] = panel
            y += pw + 42
        blocks.append(block)
    report = np.vstack(blocks)
    cv2.imencode('.png', report)[1].tofile(str(OUT / 'map_06_scale_generalization_review.png'))
    (OUT / 'scale_generalization_report.json').write_text(json.dumps({"version": 1, "fits": all_summaries}, ensure_ascii=False, indent=2) + "\n", encoding='utf-8')
    print(f"saved {OUT / 'map_06_scale_generalization_review.png'}")
    print(json.dumps({k: v[0] for k, v in floor_rows.items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
