"""Uniform scale fitting from manually marked ROI/template point pairs."""
import numpy as np


def fit_uniform_scale_translation(source, target) -> np.ndarray:
    """Least-squares q = scale * p + translation, without rotation or shear."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 2 or target.shape != source.shape or len(source) < 2:
        raise ValueError("至少需要两组有效的二维对应点")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("点对坐标必须是有限数值")
    centered_source = source - source.mean(axis=0)
    centered_target = target - target.mean(axis=0)
    denominator = float(np.sum(centered_source ** 2))
    if denominator <= 1e-12:
        raise ValueError("ROI点对重合，无法拟合scale")
    scale = float(np.sum(centered_source * centered_target) / denominator)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("点对无法拟合出正的scale，请检查对应关系")
    translation = target.mean(axis=0) - scale * source.mean(axis=0)
    return np.array([[scale, 0.0, translation[0]], [0.0, scale, translation[1]]], dtype=np.float64)
