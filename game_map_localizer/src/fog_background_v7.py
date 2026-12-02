from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import cv2
import numpy as np


@dataclass
class FogBackgroundV7Result:
    fog_mask: np.ndarray
    bg_full_mask: np.ndarray
    bg_hard_mask: np.ndarray
    bg_confidence_map: np.ndarray
    fog_core: np.ndarray
    fog_blend: np.ndarray
    bg_core_seed: np.ndarray
    bg_edge_candidate: np.ndarray
    debug_features: dict[str, np.ndarray]
    timings_ms: dict[str, float]


def _section(config: dict[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name, {})
    return value if isinstance(value, dict) else {}


def _u8(mask: np.ndarray) -> np.ndarray:
    return np.where(mask, 255, 0).astype(np.uint8)


def _reconstruct(seed: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    current = cv2.bitwise_and(seed, candidate)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    while True:
        grown = cv2.bitwise_and(cv2.dilate(current, kernel), candidate)
        if cv2.countNonZero(cv2.bitwise_xor(grown, current)) == 0:
            return current
        current = grown


def _remove_small(mask: np.ndarray, minimum: int) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    out = np.zeros_like(mask)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= minimum:
            out[labels == label] = 255
    return out


def _features(image_bgr: np.ndarray, config: dict[str, Any]) -> dict[str, np.ndarray]:
    preprocessing = _section(config, "preprocessing")
    gradient = _section(config, "gradient")
    occupancy = _section(config, "gradient_occupancy")
    local_std = _section(config, "local_std")
    rgb_kernel = max(1, int(preprocessing.get("rgb_median_kernel", 3))) | 1
    feature_kernel = max(1, int(preprocessing.get("feature_median_kernel", 5))) | 1
    smooth = cv2.medianBlur(image_bgr, rgb_kernel) if rgb_kernel > 1 else image_bgr
    rgb = cv2.cvtColor(smooth, cv2.COLOR_BGR2RGB).astype(np.float32)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)
    r, g, b = (rgb[:, :, index] for index in range(3))
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    chroma = np.maximum.reduce((r, g, b)) - np.minimum.reduce((r, g, b))
    blue_offset = b - (r + g) * 0.5

    def median(source: np.ndarray) -> np.ndarray:
        source = source.astype(np.float32)
        return cv2.medianBlur(source, feature_kernel) if feature_kernel > 1 else source

    y5, c5, b5 = median(luminance), median(chroma), median(blue_offset)
    s5, v5 = median(hsv[:, :, 1]), median(hsv[:, :, 2])
    sobel_kernel = int(gradient.get("sobel_kernel", 3))
    sobel_scale = float(gradient.get("sobel_scale", 0.125))

    def magnitude(source: np.ndarray, sigma: float) -> np.ndarray:
        blurred = cv2.GaussianBlur(source, (0, 0), sigma)
        gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=sobel_kernel, scale=sobel_scale)
        gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=sobel_kernel, scale=sobel_scale)
        return cv2.magnitude(gx, gy)

    g1 = magnitude(luminance, float(gradient.get("small_sigma", 1.2)))
    g4 = magnitude(luminance, float(gradient.get("large_sigma", 4.0)))
    rg = g4 / (g1 + float(gradient.get("ratio_epsilon", 0.5)))
    active = (g1 >= float(occupancy.get("active_threshold", 1.5))).astype(np.float32)
    window = max(1, int(occupancy.get("window", 15))) | 1
    pg15 = cv2.boxFilter(active, cv2.CV_32F, (window, window), normalize=True)
    std_window = max(1, int(local_std.get("window", 11))) | 1
    mean = cv2.boxFilter(luminance, cv2.CV_32F, (std_window, std_window), normalize=True)
    mean2 = cv2.boxFilter(luminance * luminance, cv2.CV_32F, (std_window, std_window), normalize=True)
    std11 = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
    return {"S5": s5, "V5": v5, "Y5": y5, "C5": c5, "B5": b5,
            "G1": g1, "G4": g4, "Rg": rg, "Pg15": pg15, "Std11": std11}


def segment_fog_background_v7(
    image_bgr: np.ndarray,
    room_mask: np.ndarray,
    corridor_mask: np.ndarray,
    ignore_mask: np.ndarray | None,
    config: dict[str, Any] | None = None,
) -> FogBackgroundV7Result:
    """Segment conservative known background without any distance-based fog shell."""
    config = config or {}
    started = time.perf_counter()
    map_mask = cv2.bitwise_or(room_mask, corridor_mask)
    ignore = ignore_mask if ignore_mask is not None else np.zeros_like(map_mask)
    structure_cfg = _section(config, "structure")
    kernel_size = max(1, int(structure_cfg.get("safe_dilate_kernel", 3))) | 1
    safe = cv2.dilate(
        map_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)),
        iterations=max(1, int(structure_cfg.get("safe_dilate_iterations", 1))),
    )
    domain_u8 = cv2.bitwise_not(cv2.bitwise_or(safe, ignore))
    domain = domain_u8 > 0
    distance_started = time.perf_counter()
    distance = cv2.distanceTransform((safe == 0).astype(np.uint8), cv2.DIST_L2, 5)
    distance_ms = (time.perf_counter() - distance_started) * 1000.0
    feature_started = time.perf_counter()
    features = _features(image_bgr, config)
    feature_ms = (time.perf_counter() - feature_started) * 1000.0
    s5, v5, y5, c5, b5 = (features[key] for key in ("S5", "V5", "Y5", "C5", "B5"))
    g1, rg, pg15, std11 = (features[key] for key in ("G1", "Rg", "Pg15", "Std11"))

    core_cfg = _section(config, "fog_core")
    core_seed_cfg, core_candidate_cfg = _section(core_cfg, "seed"), _section(core_cfg, "candidate")
    fog_started = time.perf_counter()
    core_seed = domain & ((s5 >= float(core_seed_cfg.get("S_direct_min", 92))) | (
        (s5 >= float(core_seed_cfg.get("S_joint_min", 88)))
        & (c5 >= float(core_seed_cfg.get("C_min", 19.0)))
        & (b5 >= float(core_seed_cfg.get("Boff_min", 14.5)))))
    core_candidate = domain & (s5 >= float(core_candidate_cfg.get("S_min", 84))) & (
        (c5 >= float(core_candidate_cfg.get("C_min", 17.5)))
        | (b5 >= float(core_candidate_cfg.get("Boff_min", 13.5))))
    fog_core = _reconstruct(_u8(core_seed), _u8(core_candidate))
    dilation_iterations = max(0, int(core_cfg.get("dilation_iterations", 0)))
    if dilation_iterations:
        fog_core = cv2.dilate(fog_core, np.ones((3, 3), np.uint8), iterations=dilation_iterations)
    fog_core_ms = (time.perf_counter() - fog_started) * 1000.0

    blend_cfg = _section(config, "fog_blend")
    blend_seed_cfg, blend_candidate_cfg = _section(blend_cfg, "seed"), _section(blend_cfg, "candidate")
    blend_started = time.perf_counter()
    blend_seed = domain & ((y5 >= float(blend_seed_cfg.get("Y_min", 50))) | (v5 >= float(blend_seed_cfg.get("V_min", 62))))
    blend_seed &= ((c5 >= float(blend_seed_cfg.get("C_min", 18.5))) | (b5 >= float(blend_seed_cfg.get("Boff_min", 14.5))))
    blend_seed &= (g1 >= float(blend_seed_cfg.get("G1_min", 2.0))) & (rg >= float(blend_seed_cfg.get("Rg_min", 0.46))) & (pg15 >= float(blend_seed_cfg.get("Pg15_min", 0.22)))
    blend_candidate = domain & ((y5 >= float(blend_candidate_cfg.get("Y_min", 47))) | (v5 >= float(blend_candidate_cfg.get("V_min", 59))))
    blend_candidate &= ((c5 >= float(blend_candidate_cfg.get("C_min", 17.0))) | (b5 >= float(blend_candidate_cfg.get("Boff_min", 13.5))))
    blend_candidate &= (g1 >= float(blend_candidate_cfg.get("G1_min", 1.3))) & (rg >= float(blend_candidate_cfg.get("Rg_min", 0.36))) & (pg15 >= float(blend_candidate_cfg.get("Pg15_min", 0.15)))
    fog_blend = _reconstruct(_u8(blend_seed), _u8(blend_candidate))
    fog_blend_ms = (time.perf_counter() - blend_started) * 1000.0
    fog_veto = cv2.bitwise_or(fog_core, fog_blend)

    narrow_cfg = _section(config, "narrow_edge")
    narrow_edge = domain & (g1 >= float(narrow_cfg.get("G1_min", 1.8))) & (
        (rg <= float(narrow_cfg.get("Rg_max", 0.42))) | (pg15 <= float(narrow_cfg.get("Pg15_max", 0.20))))
    seed_cfg = _section(config, "bg_core_seed")
    seed_started = time.perf_counter()
    anchor_zone = domain & (distance >= float(seed_cfg.get("distance_min", 1.0))) & (distance <= float(seed_cfg.get("distance_max", 18.0)))
    bg_core_seed_bool = anchor_zone & (fog_veto == 0)
    bg_core_seed_bool &= (s5 <= float(seed_cfg.get("S_max", 89))) & (y5 <= float(seed_cfg.get("Y_max", 49))) & (v5 <= float(seed_cfg.get("V_max", 61)))
    bg_core_seed_bool &= (c5 <= float(seed_cfg.get("C_max", 20.0))) & (b5 <= float(seed_cfg.get("Boff_max", 16.0)))
    bg_core_seed_bool &= (g1 <= float(seed_cfg.get("G1_max", 2.4))) & (std11 <= float(seed_cfg.get("Std11_max", 1.30)))
    bg_core_seed = _remove_small(_u8(bg_core_seed_bool), int(seed_cfg.get("min_component_area", 12)))
    bg_seed_ms = (time.perf_counter() - seed_started) * 1000.0

    stable_cfg = _section(config, "bg_stable_candidate")
    bg_color_support = domain & (s5 <= float(stable_cfg.get("S_max", 92))) & (y5 <= float(stable_cfg.get("Y_max", 52)))
    bg_color_support &= (v5 <= float(stable_cfg.get("V_max", 64))) & (c5 <= float(stable_cfg.get("C_max", 21.0))) & (b5 <= float(stable_cfg.get("Boff_max", 16.5)))
    bg_stable = bg_color_support & (fog_veto == 0) & (g1 <= float(stable_cfg.get("G1_max", 3.2)))
    ring_started = time.perf_counter()
    ring_cfg = _section(config, "bg_ring_support")
    outer = max(3, int(ring_cfg.get("outer_window", 15))) | 1
    inner = max(1, int(ring_cfg.get("inner_window", 5))) | 1
    support_f = bg_color_support.astype(np.float32)
    domain_f = domain.astype(np.float32)
    outer_bg = cv2.boxFilter(support_f, cv2.CV_32F, (outer, outer), normalize=False)
    inner_bg = cv2.boxFilter(support_f, cv2.CV_32F, (inner, inner), normalize=False)
    outer_domain = cv2.boxFilter(domain_f, cv2.CV_32F, (outer, outer), normalize=False)
    inner_domain = cv2.boxFilter(domain_f, cv2.CV_32F, (inner, inner), normalize=False)
    pbg_ring = np.clip((outer_bg - inner_bg) / np.maximum(outer_domain - inner_domain, 1e-6), 0.0, 1.0)
    ring_ms = (time.perf_counter() - ring_started) * 1000.0

    edge_cfg = _section(config, "bg_edge_candidate")
    bg_edge = domain & (fog_veto == 0) & (distance <= float(edge_cfg.get("distance_max", 6.0))) & narrow_edge
    bg_edge &= (s5 <= float(edge_cfg.get("S_max", 95))) & (y5 <= float(edge_cfg.get("Y_max", 58))) & (v5 <= float(edge_cfg.get("V_max", 70)))
    bg_edge &= (c5 <= float(edge_cfg.get("C_max", 24.0))) & (b5 <= float(edge_cfg.get("Boff_max", 19.0))) & (pbg_ring >= float(edge_cfg.get("min_ring_support", 0.30)))
    bg_candidate = _u8(bg_stable | bg_edge)
    reconstruction_started = time.perf_counter()
    bg_full = _reconstruct(bg_core_seed, bg_candidate)
    reconstruction_ms = (time.perf_counter() - reconstruction_started) * 1000.0

    validation_started = time.perf_counter()
    validation_cfg = _section(config, "bg_component_validation")
    count, labels, stats, _ = cv2.connectedComponentsWithStats((bg_full > 0).astype(np.uint8), 8)
    validated = np.zeros_like(bg_full)
    near_structure = distance <= float(validation_cfg.get("structure_proximity_distance", 8.0))
    for label in range(1, count):
        pixels = labels == label
        if (int(stats[label, cv2.CC_STAT_AREA]) >= int(validation_cfg.get("min_area", 24))
                and int(np.count_nonzero((bg_core_seed > 0) & pixels)) >= int(validation_cfg.get("min_core_seed_pixels", 12))
                and int(np.count_nonzero(near_structure & pixels)) >= int(validation_cfg.get("min_near_structure_pixels", 8))):
            validated[pixels] = 255
    bg_full = validated
    validation_ms = (time.perf_counter() - validation_started) * 1000.0

    hard_cfg = _section(config, "bg_hard")
    core_hard_cfg, edge_hard_cfg = _section(hard_cfg, "core"), _section(hard_cfg, "edge")
    bg_core_hard = (bg_full > 0) & (s5 <= float(core_hard_cfg.get("S_max", 90))) & (c5 <= float(core_hard_cfg.get("C_max", 20.0))) & (b5 <= float(core_hard_cfg.get("Boff_max", 16.0)))
    edge_ring_min = float(edge_hard_cfg.get("min_ring_support", ring_cfg.get("hard_edge_min_fraction", 0.35)))
    bg_edge_hard = (bg_full > 0) & bg_edge & (pbg_ring >= edge_ring_min)
    bg_hard = _u8(bg_core_hard | bg_edge_hard)
    confidence_cfg = _section(config, "confidence")
    confidence = np.zeros_like(distance, dtype=np.float32)
    confidence[bg_full > 0] = float(confidence_cfg.get("bg_full", 0.55))
    confidence[bg_edge_hard] = float(confidence_cfg.get("bg_edge_hard", 0.75))
    confidence[bg_core_hard] = float(confidence_cfg.get("bg_core_hard", 1.0))
    # Production/display Fog is intentionally precision-first: only pixels
    # supported by the Fog Core or Broad Fog Blend veto are final Fog. Other
    # domain pixels remain unclassified/neutral rather than being shown as a
    # wall-adjacent fog band.
    fog = _u8((fog_core > 0) | (fog_blend > 0))
    total_ms = (time.perf_counter() - started) * 1000.0
    timings = {"photometric_gradient": feature_ms, "distance": distance_ms, "fog_core": fog_core_ms,
               "fog_blend": fog_blend_ms, "bg_seed": bg_seed_ms, "ring_support": ring_ms,
               "reconstruction": reconstruction_ms, "component_validation": validation_ms, "total": total_ms}
    debug = {"M_safe": safe, "distance_D": distance, **features, "fog_core_seed": _u8(core_seed),
             "fog_core": fog_core, "fog_blend_seed": _u8(blend_seed), "fog_blend": fog_blend,
             "fog_veto": fog_veto, "fog_mask_strong": fog, "narrow_edge": _u8(narrow_edge), "bg_core_seed": bg_core_seed,
             "bg_color_support": _u8(bg_color_support), "Pbg_ring": pbg_ring,
             "bg_stable_candidate": _u8(bg_stable), "bg_edge_candidate": _u8(bg_edge),
             "BG_full": bg_full, "BG_core_hard": _u8(bg_core_hard), "BG_edge_hard": _u8(bg_edge_hard),
             "BG_hard": bg_hard, "bg_confidence": confidence}
    return FogBackgroundV7Result(fog, bg_full, bg_hard, confidence, fog_core, fog_blend,
                                 bg_core_seed, _u8(bg_edge), debug, timings)
