from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tkinter as tk

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from annotation_tool.app.main_window import AnnotationWindow


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-root", type=Path, default=Path(r"D:\IVH\fog_background_annotation_precropped_crop_only"))
    parser.add_argument("--dataset-root", type=Path, default=Path(r"D:\IVH\fog_background_annotation_dataset"))
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "config" / "annotation_config.yaml")
    args = parser.parse_args()
    root = tk.Tk()
    AnnotationWindow(root, args.samples_root, args.dataset_root, args.config)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
