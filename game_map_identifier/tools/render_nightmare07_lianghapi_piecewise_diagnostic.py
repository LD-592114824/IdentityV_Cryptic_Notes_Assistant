"""Render global versus piecewise 07 1F route alignment for diagnosis."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from calibrate_nightmare_lianghapi_uniform_routes import OUT_PATH, route_path
from calibrate_nightmare_zhanshi_route_affines import DEFAULT_CLEAN_ROOT, clean_template_path, read_image


OUT = OUT_PATH.parent.parent / "assets" / "debug" / "nightmare_07_lianghapi_piecewise_diagnostic.png"


def warp_piecewise(template: np.ndarray, route_size: tuple[int, int], piecewise: dict) -> np.ndarray:
    route_w, route_h = route_size
    top = np.asarray(piecewise["upper_matrix"], dtype=np.float32)
    bottom = np.asarray(piecewise["lower_matrix"], dtype=np.float32)
    blend_start, blend_end = (int(value) for value in piecewise["source_y_blend"])
    result = np.zeros((route_h, route_w, 3), dtype=np.uint8)
    for y in range(template.shape[0]):
        weight = 0.0 if y <= blend_start else 1.0 if y >= blend_end else (y - blend_start) / (blend_end - blend_start)
        matrix = (top * (1.0 - weight) + bottom * weight).astype(np.float32)
        row = template[y : y + 1]
        warped = cv2.warpAffine(row, matrix, (route_w, route_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        mask = cv2.warpAffine(np.full(row.shape[:2], 255, dtype=np.uint8), matrix, (route_w, route_h), flags=cv2.INTER_NEAREST)
        result[mask > 0] = warped[mask > 0]
    return result


def overlay(route: np.ndarray, warped: np.ndarray) -> np.ndarray:
    result = route.copy()
    mask = np.max(warped, axis=2) > 18
    mixed = cv2.addWeighted(route, 0.48, warped, 0.52, 0.0)
    result[mask] = mixed[mask]
    return result


def main() -> int:
    data = json.loads(OUT_PATH.read_text(encoding="utf-8-sig"))
    record = data["maps"]["nightmare_07_1st"]
    route = read_image(route_path(7))
    template = read_image(clean_template_path(DEFAULT_CLEAN_ROOT, 7, "1st"))
    route_h, route_w = route.shape[:2]
    global_warp = cv2.warpAffine(template, np.asarray(record["matrix"], dtype=np.float32), (route_w, route_h))
    piecewise_warp = warp_piecewise(template, (route_w, route_h), record["piecewise"])
    panels = [route, overlay(route, global_warp), overlay(route, piecewise_warp)]
    labels = ("ROUTE", "SINGLE LOWER MATRIX", "PIECEWISE CANDIDATE")
    resized = [cv2.resize(panel, (420, round(panel.shape[0] * 420 / panel.shape[1])), interpolation=cv2.INTER_AREA) for panel in panels]
    header = np.full((50, 420 * 3, 3), (26, 29, 34), dtype=np.uint8)
    for index, label in enumerate(labels):
        cv2.putText(header, label, (12 + 420 * index, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
    body = np.hstack(resized)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", np.vstack((header, body)))
    if not ok:
        raise RuntimeError("failed to encode diagnostic")
    encoded.tofile(str(OUT))
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
