from types import SimpleNamespace

import cv2
import numpy as np

from src.overlay_affine_refiner import refine_overlay_roi_to_template_affine


def test_overlay_affine_refiner_recovers_small_linear_error() -> None:
    template_edge = np.zeros((500, 600), dtype=np.uint8)
    cv2.rectangle(template_edge, (110, 90), (470, 390), 255, 2)
    cv2.line(template_edge, (180, 90), (180, 300), 255, 2)
    cv2.line(template_edge, (180, 300), (420, 300), 255, 2)
    true_matrix = np.float32([[0.675, 0.006, 30.0], [-0.004, 0.665, 24.0]])
    template_to_roi = cv2.invertAffineTransform(true_matrix)
    roi_edge = cv2.warpAffine(template_edge, template_to_roi, (900, 760), flags=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(roi_edge)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    cropped = roi_edge[bbox[1] : bbox[1] + bbox[3], bbox[0] : bbox[0] + bbox[2]]
    initial_origin = true_matrix[:, :2] @ np.float32([bbox[0], bbox[1]]) + true_matrix[:, 2]
    template = SimpleNamespace(edge_mask=template_edge, crop_offset=(0, 0))
    refined, diagnostics = refine_overlay_roi_to_template_affine(
        observation_edge_mask=cropped,
        observation_bbox=bbox,
        template=template,
        best_position=(float(initial_origin[0]), float(initial_origin[1])),
        best_scale=0.67,
        cfg={
            "overlay_affine_refine_enabled": True,
            "overlay_affine_refine_min_points": 30,
            "overlay_affine_refine_max_edge_distance": 12.0,
            "overlay_affine_refine_max_linear_change": 0.04,
            "overlay_affine_refine_max_anchor_shift": 15.0,
            "overlay_affine_refine_min_improvement": 0.05,
        },
    )
    assert refined is not None
    assert diagnostics["accepted"] is True
    assert diagnostics["after_median"] < diagnostics["before_median"]
    sample = np.float32([[bbox[0], bbox[1]], [bbox[0] + bbox[2], bbox[1]], [bbox[0], bbox[1] + bbox[3]]])
    expected = cv2.transform(sample.reshape(1, -1, 2), true_matrix).reshape(-1, 2)
    actual = cv2.transform(sample.reshape(1, -1, 2), refined).reshape(-1, 2)
    assert float(np.median(np.linalg.norm(actual - expected, axis=1))) < 2.5
