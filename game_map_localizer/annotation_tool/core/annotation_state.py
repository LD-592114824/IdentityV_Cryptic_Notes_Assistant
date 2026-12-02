from __future__ import annotations

from dataclasses import dataclass, field
import copy

import cv2
import numpy as np


FOG = 0
BACKGROUND = 1
IGNORE = 255


@dataclass
class AnnotationState:
    image: np.ndarray
    structure_ignore: np.ndarray
    other_ignore: np.ndarray
    manual_fog: np.ndarray = field(init=False)
    manual_bg: np.ndarray = field(init=False)
    transition: np.ndarray = field(init=False)
    auto_transition: np.ndarray = field(init=False)
    auto_fog: np.ndarray = field(init=False)
    auto_bg: np.ndarray = field(init=False)
    auto_erase: np.ndarray = field(init=False)
    probability_bg: np.ndarray = field(init=False)
    label: np.ndarray = field(init=False)
    weight: np.ndarray = field(init=False)
    status: str = "unlabelled"
    edit_bbox: tuple[int, int, int, int] | None = None
    transition_hole_repair: dict | None = None

    def __post_init__(self) -> None:
        shape = self.image.shape[:2]
        for name in ("manual_fog", "manual_bg", "transition", "auto_transition", "auto_fog", "auto_bg", "auto_erase"):
            setattr(self, name, np.zeros(shape, np.uint8))
        self.probability_bg = np.full(shape, 0.5, np.float32)
        self.label = np.full(shape, IGNORE, np.uint8)
        self.weight = np.zeros(shape, np.uint8)

    @property
    def ignore(self) -> np.ndarray:
        effective_structure = cv2.bitwise_and(self.structure_ignore, cv2.bitwise_not(self.auto_erase))
        return cv2.bitwise_or(effective_structure, self.other_ignore)

    def snapshot(self) -> dict:
        keys = ("manual_fog", "manual_bg", "transition", "auto_transition", "auto_fog", "auto_bg", "auto_erase",
                "probability_bg", "label", "weight", "status", "edit_bbox", "transition_hole_repair")
        return {key: copy.deepcopy(getattr(self, key)) for key in keys}

    def restore(self, snapshot: dict) -> None:
        for key, value in snapshot.items():
            setattr(self, key, copy.deepcopy(value))

    def paint(self, mode: str, x: int, y: int, radius: int) -> None:
        self.paint_line(mode, x, y, x, y, radius)

    @staticmethod
    def _draw_brush_line(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int, radius: int, value) -> None:
        distance = int(max(abs(int(x1) - int(x0)), abs(int(y1) - int(y0))))
        if distance <= 0:
            cv2.circle(mask, (int(x0), int(y0)), int(radius), value, -1)
            return
        xs = np.linspace(int(x0), int(x1), distance + 1)
        ys = np.linspace(int(y0), int(y1), distance + 1)
        for x, y in zip(xs, ys):
            cv2.circle(mask, (int(round(x)), int(round(y))), int(radius), value, -1)

    def paint_line(self, mode: str, x0: int, y0: int, x1: int, y1: int, radius: int) -> None:
        masks = {"fog": self.manual_fog, "background": self.manual_bg,
                 "transition": self.transition}
        radius = max(0, int(radius))
        draw = self._draw_brush_line
        if mode == "eraser":
            for mask in masks.values():
                draw(mask, x0, y0, x1, y1, radius, 0)
            draw(self.auto_fog, x0, y0, x1, y1, radius, 0)
            draw(self.auto_bg, x0, y0, x1, y1, radius, 0)
            draw(self.auto_transition, x0, y0, x1, y1, radius, 0)
            draw(self.auto_erase, x0, y0, x1, y1, radius, 255)
            # Remove the prior V7/refinement probability in the same region;
            # otherwise Build Trimap would recreate the erased Fog/BG label.
            draw(self.probability_bg, x0, y0, x1, y1, radius, 0.5)
            draw(self.label, x0, y0, x1, y1, radius, IGNORE)
            draw(self.weight, x0, y0, x1, y1, radius, 0)
        else:
            target = masks[mode]
            draw(target, x0, y0, x1, y1, radius, 255)
            if mode == "fog":
                draw(self.manual_bg, x0, y0, x1, y1, radius, 0)
                draw(self.transition, x0, y0, x1, y1, radius, 0)
                draw(self.auto_transition, x0, y0, x1, y1, radius, 0)
            elif mode == "background":
                draw(self.manual_fog, x0, y0, x1, y1, radius, 0)
                draw(self.transition, x0, y0, x1, y1, radius, 0)
                draw(self.auto_transition, x0, y0, x1, y1, radius, 0)
            else:
                draw(self.manual_fog, x0, y0, x1, y1, radius, 0)
                draw(self.manual_bg, x0, y0, x1, y1, radius, 0)
        left = min(x0, x1) - radius
        top = min(y0, y1) - radius
        right = max(x0, x1) + radius + 1
        bottom = max(y0, y1) + radius + 1
        if self.edit_bbox is None:
            self.edit_bbox = (left, top, right, bottom)
        else:
            a, b, c, d = self.edit_bbox
            self.edit_bbox = (min(a, left), min(b, top), max(c, right), max(d, bottom))
        self.status = "in_progress"
