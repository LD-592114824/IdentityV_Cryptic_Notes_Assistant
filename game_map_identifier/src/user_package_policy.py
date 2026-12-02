"""Release defaults: preserve user state, never archive automatic diagnostics."""

USER_PACKAGE_DEFAULTS = {
    "debug_artifacts_enabled": False,
    "debug_save": False,
    "debug_auto_cleanup_enabled": False,
    "semantic_cv_debug_candidate_count": 0,
    "semantic_cv_development_roi_capture_enabled": False,
    "semantic_cv_save_floor_detection_debug": False,
    "semantic_cv_save_full_debug_images": False,
    "semantic_cv_save_debug_images": False,
    "semantic_cv_save_process_logs": False,
    "semantic_cv_save_rendered_debug_images": False,
    "semantic_cv_save_timing_metrics": False,
    "semantic_cv_save_overlay_debug_image": False,
    "semantic_cv_save_particle_debug": False,
    "semantic_cv_persistent_worker_enabled": True,
    "semantic_cv_require_alignment_visible_before_player_detection": True,
}


def debug_artifacts_enabled(app):
    return bool(app.get("debug_artifacts_enabled", True))


def debug_output_dir(app, path):
    if debug_artifacts_enabled(app):
        path.mkdir(parents=True, exist_ok=True)
    return path
