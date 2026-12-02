from dataclasses import dataclass


@dataclass(frozen=True)
class EntranceDetection:
    bbox: tuple[float, float, float, float]  # xyxy in original ROI pixels
    confidence: float

    @property
    def center(self):
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
