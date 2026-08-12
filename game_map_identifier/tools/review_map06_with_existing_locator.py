"""Review fixed map_06 scales using the production semantic matcher."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
LOCALIZER_ROOT = REPO_ROOT / "game_map_localizer"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from game_map_localizer.src.color_segmenter import segment_map
from game_map_localizer.src.masked_matcher import match_single_frame
from game_map_localizer.src.roi_extractor import component_content_bbox
from game_map_localizer.src.template_preprocessor import load_processed_template
from game_map_localizer.src.utils import imread_unicode, load_yaml

PACKAGE = Path(r"C:\Users\LD\Desktop\摸金工具\IdentityV_Cryptic_Notes_Assistant_V4.2")
LOCATION_ROOT = PACKAGE / "assets" / "debug" / "semantic_cv_location"
OUT = PACKAGE / "assets" / "debug" / "map_06_production_alignment_review"
TEMPLATES = {
    "map_06_1st": PACKAGE / "data" / "templates" / "first_floor" / "map_06_1st.png",
    "map_06_2nd": PACKAGE / "data" / "templates" / "second_floor" / "map_06_2nd.png",
}
SCALES = {"map_06_1st": 0.624309540, "map_06_2nd": 0.622862577}


def crop_segmentation(segmentation, bbox):
    x, y, w, h = bbox
    def crop(value):
        return value[y:y+h, x:x+w].copy() if value is not None else None
    return type(segmentation)(**{name: crop(getattr(segmentation, name)) for name in segmentation.__dataclass_fields__})


def checker(template, warped, valid, tile=75):
    out = template.copy()
    for y in range(0, out.shape[0], tile):
        for x in range(0, out.shape[1], tile):
            if (x // tile + y // tile) % 2:
                v = valid[y:y+tile, x:x+tile]
                block = out[y:y+tile, x:x+tile]
                block[v] = warped[y:y+tile, x:x+tile][v]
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


def render_row(template, roi, matrix, bbox):
    size = (template.shape[1], template.shape[0])
    warped = cv2.warpAffine(roi, matrix, size, flags=cv2.INTER_LINEAR)
    x, y, w, h = bbox
    # The saved observation rectangle is the exact map-content area used by
    # the production matcher.  Use it as visual coverage instead of showing
    # only segmented corridor pixels, which made valid alignment look sparse.
    coverage = np.zeros(roi.shape[:2], dtype=np.uint8)
    coverage[y:y+h, x:x+w] = 255
    valid = cv2.warpAffine(coverage, matrix, size, flags=cv2.INTER_NEAREST) > 0
    mixed = cv2.addWeighted(template, .5, warped, .5, 0)
    overlay = template.copy(); overlay[valid] = mixed[valid]
    panels = [template, overlay, checker(template, warped, valid), edge(template, warped, valid)]
    return [cv2.resize(panel, (270, 270), interpolation=cv2.INTER_AREA) for panel in panels]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    blocks = []
    for map_id, template_path in TEMPLATES.items():
        template = imread_unicode(template_path)
        scale = SCALES[map_id]
        samples = []
        for sample_dir in sorted(LOCATION_ROOT.glob(f"*_{map_id}")):
            roi_path = sample_dir / "input_roi.png"
            result_path = sample_dir / "result.json"
            config_path = sample_dir / "config_runtime.json"
            if not roi_path.is_file() or not result_path.is_file() or not config_path.is_file():
                continue
            saved = json.loads(result_path.read_text(encoding="utf-8-sig"))
            runtime_cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
            roi = imread_unicode(roi_path)
            segmentation = segment_map(roi, runtime_cfg)
            bbox = tuple(int(value) for value in saved.get("observation_bbox", ()))
            if len(bbox) != 4:
                continue
            x, y, w, h = bbox
            if w * h < 90000:
                continue
            observation = crop_segmentation(segmentation, bbox)
            processed_dir = Path(str(runtime_cfg["processed_template_dir"]))
            processed = load_processed_template(processed_dir, map_id)
            search_cfg = copy.deepcopy(runtime_cfg)
            search_cfg.update({"fixed_scale": scale, "top_k": 8, "candidate_pool_size": 48, "candidate_border_padding": 256, "geometric_review_enabled": True, "enable_particle_filter": False})
            result = match_single_frame(template=processed, observation=observation, cfg=search_cfg, player_roi=None)
            if result.best_position is None or not result.top_k_candidates:
                continue
            best_x, best_y = result.best_position
            crop_x, crop_y = processed.crop_offset
            matrix = np.float32([[scale, 0, best_x - scale * x + crop_x], [0, scale, best_y - scale * y + crop_y]])
            # Compare production structure against clean template edges after the exact runtime transform.
            target_edges = cv2.Canny(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), 50, 150) > 0
            source_edges = cv2.Canny(cv2.cvtColor(cv2.warpAffine(roi, matrix, (template.shape[1], template.shape[0])), cv2.COLOR_BGR2GRAY), 50, 150) > 0
            overlap = int(np.count_nonzero(target_edges & source_edges))
            summary = {"map_id": map_id, "sample": sample_dir.name, "roi_path": str(roi_path), "scale_fixed": scale, "matrix_roi_to_template": matrix.tolist(), "observation_bbox": [int(v) for v in bbox], "best_position_processed_template": [int(best_x), int(best_y)], "alignment_score": float(result.top_k_candidates[0].score), "alignment_margin": float(result.top_k_candidates[0].score - (result.top_k_candidates[1].score if len(result.top_k_candidates) > 1 else 0.0)), "edge_overlap_px": overlap}
            report[f"{map_id}/{sample_dir.name}"] = summary
            samples.append((sample_dir.name, render_row(template, roi, matrix, bbox), summary))
        pw, meta, head = 270, 170, 88
        block = np.full((head + len(samples) * (pw + 42), meta + 4 * pw, 3), (20, 12, 8), np.uint8)
        cv2.putText(block, f"{map_id} - production fixed-scale alignment review", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, .58, (245,245,245), 2, cv2.LINE_AA)
        cv2.putText(block, f"same fitted scale={scale:.9f} | translation from existing matcher | {len(samples)} ROIs", (16, 59), cv2.FONT_HERSHEY_SIMPLEX, .39, (210,190,175), 1, cv2.LINE_AA)
        for i, label in enumerate(("CLEAN TEMPLATE", "50 / 50 OVERLAY", "CHECKERBOARD", "EDGE CHECK")):
            cv2.putText(block, label, (meta+i*pw+10, 80), cv2.FONT_HERSHEY_SIMPLEX, .39, (235,235,235), 1, cv2.LINE_AA)
        y0 = head
        for name, panels, summary in samples:
            cv2.putText(block, name[:22], (10, y0+20), cv2.FONT_HERSHEY_SIMPLEX, .31, (235,220,200), 1, cv2.LINE_AA)
            cv2.putText(block, f"score {summary['alignment_score']:.3f}", (10, y0+42), cv2.FONT_HERSHEY_SIMPLEX, .31, (190,170,155), 1, cv2.LINE_AA)
            state = "review" if summary["alignment_score"] < 0.70 else "matched"
            state_color = (70, 135, 220) if state == "review" else (155, 220, 170)
            cv2.putText(block, f"{state}  edge {summary['edge_overlap_px']}", (10, y0+62), cv2.FONT_HERSHEY_SIMPLEX, .31, state_color, 1, cv2.LINE_AA)
            for i, panel in enumerate(panels): block[y0:y0+pw, meta+i*pw:meta+(i+1)*pw] = panel
            y0 += pw + 42
        blocks.append(block)
    output = np.vstack(blocks)
    cv2.imencode('.png', output)[1].tofile(str(OUT / 'map_06_production_alignment_review.png'))
    (OUT / 'production_alignment_report.json').write_text(json.dumps({"version": 1, "fits": report}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(OUT / 'map_06_production_alignment_review.png')
    print(f"samples={len(report)}")


if __name__ == '__main__':
    main()
