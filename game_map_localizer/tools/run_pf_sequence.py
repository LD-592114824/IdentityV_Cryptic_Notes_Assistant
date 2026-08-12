from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from localize_frame import localize_image
from src.particle_filter import ParticleFilterLocalizer
from src.template_preprocessor import load_processed_template
from src.utils import draw_label, ensure_dir, imwrite_unicode, load_yaml, resolve_path, timestamp


def parse_capture_time(path: Path):
    match = re.search(r"_(\d{8}_\d{6}_\d{3})_\d{4}$", path.stem)
    if not match:
        return None
    from datetime import datetime

    return datetime.strptime(match.group(1), "%Y%m%d_%H%M%S_%f")


def candidate_observations(result: dict, *, top_n: int, score_power: float) -> list[tuple[float, float, float, float]]:
    player_roi = result.get("player_roi")
    if not player_roi:
        return []
    observations: list[tuple[float, float, float, float]] = []
    candidates = sorted(result.get("top_k_candidates", []) or [], key=lambda item: float(item.get("score") or 0.0), reverse=True)
    for item in candidates[: max(1, int(top_n))]:
        top_left = item.get("top_left")
        scale = item.get("scale")
        score = item.get("score")
        if top_left is None or scale is None or score is None:
            continue
        x = float(top_left[0]) + float(player_roi[0]) * float(scale)
        y = float(top_left[1]) + float(player_roi[1]) * float(scale)
        observations.append((x, y, float(scale), float(score) ** float(score_power)))
    return observations


def draw_overview(template_image: np.ndarray, rows: list[dict], particles: np.ndarray | None) -> np.ndarray:
    out = template_image.copy()
    if particles is not None and len(particles):
        weights = particles[:, 3]
        keep = np.argsort(weights)[-min(350, len(weights)) :]
        for idx in keep:
            x, y = particles[idx, 0], particles[idx, 1]
            cv2.circle(out, (int(round(x)), int(round(y))), 1, (255, 180, 80), -1, cv2.LINE_AA)
    single_points = []
    pf_points = []
    for row in rows:
        sp = row.get("single_player_crop")
        pp = row.get("pf_player_crop")
        if sp:
            single_points.append((int(round(sp[0])), int(round(sp[1]))))
        if pp:
            pf_points.append((int(round(pp[0])), int(round(pp[1]))))
    for i in range(1, len(single_points)):
        cv2.line(out, single_points[i - 1], single_points[i], (0, 180, 255), 2, cv2.LINE_AA)
    for i in range(1, len(pf_points)):
        cv2.line(out, pf_points[i - 1], pf_points[i], (0, 255, 255), 2, cv2.LINE_AA)
    for idx, row in enumerate(rows, 1):
        sp = row.get("single_player_crop")
        pp = row.get("pf_player_crop")
        if sp:
            sx, sy = int(round(sp[0])), int(round(sp[1]))
            cv2.circle(out, (sx, sy), 6, (0, 160, 255), -1, cv2.LINE_AA)
            draw_label(out, str(idx), (sx + 7, sy - 5), (0, 160, 255))
        if pp:
            px, py = int(round(pp[0])), int(round(pp[1]))
            cv2.circle(out, (px, py), 8, (0, 255, 255), 2, cv2.LINE_AA)
    draw_label(out, "orange=single frame, cyan=particle filter", (12, 28), (0, 255, 255))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run particle-filter validation on a continuous ROI sequence.")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--map-id", required=True)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--output-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--particle-count", type=int, default=1600)
    parser.add_argument("--motion-noise", type=float, default=45.0)
    parser.add_argument("--observation-noise", type=float, default=10.0)
    parser.add_argument("--init-spread", type=float, default=14.0)
    parser.add_argument("--top-n-observations", type=int, default=1)
    parser.add_argument("--score-power", type=float, default=10.0)
    parser.add_argument("--confidence-bias", type=float, default=2.0)
    parser.add_argument("--relocalize-dt", type=float, default=3.0)
    parser.add_argument("--max-predict-dt", type=float, default=2.0, help="Cap predict dt; 0 means no cap.")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    input_dir = Path(args.input_dir)
    files = sorted([p for p in input_dir.glob("*.png") if p.is_file()])
    if not files:
        raise RuntimeError(f"No png files found: {input_dir}")

    output_root = ensure_dir(Path(args.output_dir) / f"{timestamp()}_{args.map_id}_pf_sequence")
    frame_output_root = ensure_dir(output_root / "frames")
    params_path = output_root / "pf_params.json"
    params_path.write_text(
        json.dumps(
            {
                "particle_count": int(args.particle_count),
                "motion_noise": float(args.motion_noise),
                "observation_noise": float(args.observation_noise),
                "init_spread": float(args.init_spread),
                "top_n_observations": int(args.top_n_observations),
                "score_power": float(args.score_power),
                "confidence_bias": float(args.confidence_bias),
                "relocalize_dt": float(args.relocalize_dt),
                "max_predict_dt": float(args.max_predict_dt),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    template = load_processed_template(resolve_path(ROOT, cfg["processed_template_dir"]), args.map_id)
    pf = ParticleFilterLocalizer(
        count=int(args.particle_count),
        motion_noise=float(args.motion_noise),
        scale_noise=0.0005,
        observation_noise=float(args.observation_noise),
    )
    rows: list[dict] = []

    for idx, path in enumerate(files, 1):
        frame_dir = ensure_dir(frame_output_root / f"{idx:04d}")
        local_cfg = dict(cfg)
        local_cfg["output_dir"] = str(frame_dir)
        temp_cfg = output_root / f"config_frame_{idx:04d}.yaml"
        temp_cfg.write_text(__import__("yaml").safe_dump(local_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        result = localize_image(str(temp_cfg), str(path), args.map_id)
        observations = candidate_observations(result, top_n=int(args.top_n_observations), score_power=float(args.score_power))
        if pf.initialized:
            dt = float(args.dt)
            if idx > 1:
                prev_time = parse_capture_time(files[idx - 2])
                curr_time = parse_capture_time(path)
                if prev_time is not None and curr_time is not None:
                    dt = max(0.1, (curr_time - prev_time).total_seconds())
            predict_dt = dt if float(args.max_predict_dt) <= 0 else min(dt, float(args.max_predict_dt))
            if observations and float(args.relocalize_dt) > 0 and dt >= float(args.relocalize_dt):
                pf.relocalize(observations)
            else:
                pf.predict_without_observation(predict_dt)
        if observations:
            if not pf.initialized:
                best = observations[0]
                pf.reset(best[0], best[1], best[2], spread=float(args.init_spread))
            confidence = max(0.15, float(result.get("confidence") or 0.0) + float(args.confidence_bias))
            pf.update_by_observations(observations, confidence=confidence)
        estimate = pf.estimate()
        pf_point = [estimate.x, estimate.y] if estimate is not None else None
        row = {
            "index": idx,
            "file": str(path),
            "score": result["top_k_candidates"][0]["score"] if result.get("top_k_candidates") else None,
            "gap": result.get("confidence"),
            "low_confidence": result.get("low_confidence"),
            "single_player_crop": result.get("player_position_in_template_crop"),
            "single_player_full": result.get("player_position_in_template"),
            "pf_player_crop": pf_point,
            "observations": observations,
            "debug_paths": result.get("debug_paths", {}),
        }
        rows.append(row)

    overview = draw_overview(template.image, rows, pf.particles if pf.initialized else None)
    overview_path = output_root / "pf_sequence_overview.png"
    imwrite_unicode(overview_path, overview)
    summary_path = output_root / "pf_sequence_summary.json"
    summary_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {output_root}")
    print(f"params: {params_path}")
    print(f"summary: {summary_path}")
    print(f"overview: {overview_path}")
    print(f"{'#':>2} {'score':>8} {'gap':>8} {'single_crop':>24} {'pf_crop':>24}")
    for row in rows:
        single = row.get("single_player_crop")
        pf_crop = row.get("pf_player_crop")
        single_text = "-" if not single else str([round(v, 1) for v in single])
        pf_text = "-" if not pf_crop else str([round(v, 1) for v in pf_crop])
        score = "-" if row.get("score") is None else f"{row['score']:.3f}"
        gap = "-" if row.get("gap") is None else f"{row['gap']:.3f}"
        print(f"{row['index']:>2} {score:>8} {gap:>8} {single_text:>24} {pf_text:>24}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
