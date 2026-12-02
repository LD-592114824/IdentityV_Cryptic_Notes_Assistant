# V7 Fog / Background Annotation Tool

This tool turns V7 predictions into proposals, then lets an annotator add sparse Fog, Background and Transition scribbles. Local refinement produces `P_BG`; conservative thresholds create hard labels while ambiguous pixels remain Ignore.

## Run

```powershell
cd D:\IVH\python-opencv-16-1-16-16\game_map_localizer
python annotation_tool\main.py
```

Optional paths:

```powershell
python annotation_tool\main.py --samples-root <semantic_cv_location> --dataset-root <dataset>
```

The GUI uses Tkinter so it runs in the current environment without Qt. If `scikit-image` is installed, local refinement uses `skimage.segmentation.random_walker`; otherwise it explicitly reports `opencv_weighted_distance`. Superpixels similarly report `skimage.slic` or `grid_fallback`.

The annotation queue contains all main-program crop-only samples with `roi.png` and `meta.json`. Raw `input_roi.png` is used only as the source for the one-time crop cache; no mask files are written to the cache. Room/corridor masks are derived in memory when V7 is run.

The three image panes are:

- `Original ROI`: the complete `original_roi.png` (or `input_roi.png` fallback).
- `Scribble / V7 overlay`: the cropped ROI used by segmentation and painting.
- `Probability / Trimap`: the selected probability, Trimap or V7 view.

## Interaction

- `F`, `B`, `U`, `E`: Fog, Background, Transition, Eraser.
- `[` / `]`: change brush size (1, 3, 5, 9, 17 px).
- Mouse wheel: zoom; middle-drag: pan; Alt+click: label current superpixel.
- `Run V7` computes proposals; `Accept V7 seeds` imports them as translucent auto seeds.
- After `Run V7`, the left pane shows strong V7 Fog and the initial BG proposal. Click `Accept V7 seeds` to import validated V7 BG plus only the wall-edge recovery band as editable automatic BG. Other weak Fog/uncertain pixels remain neutral. Eraser can remove those auto labels; after `Build trimap`, erased pixels return to neutral gray.
- `Run Pilot` runs the SegFormer-B0 multitask pilot pre-labeler and immediately imports the remaining Fog/BG/Transition prediction into editable auto layers. Its predicted masks are subtracted by the current room/corridor structure mask first, so structure pixels are not pre-labeled as Fog, BG, or Transition. Eraser and manual brushes can revise the imported result before `Build trimap`; `Accept Pilot` reapplies the current Pilot result if needed.
- If the annotator was launched by a Python that has no `torch`, `Run Pilot` automatically executes inference through `D:\IVH\.venv\Scripts\python.exe`. The launcher batch also prefers `D:\IVH\.venv\Scripts\pythonw.exe`.
- `Local refine` only updates the edited patch and requires both Fog and BG seeds.
- `Build trimap` saves uncertainty as Ignore rather than forcing a binary label.
- Manual Fog/BG strokes can correct an automatically derived structure-ignore region; only explicit Transition/UI ignore remains final.
- `检测小洞` previews tiny unpainted connected components that are locally surrounded by Transition/Fog/BG and safe to fill as Transition. It uses connected components plus two-ring neighborhood statistics, not global morphological closing.
- `应用修补` fills the previewed candidates into the editable Transition layer as one undoable action. It writes component diagnostics to `logs/annotation_repair_log.csv` on apply; preview never modifies or saves annotations.
- `Status filter` in the top toolbar filters navigation and immediately opens an ROI in the chosen status.
- `Map`, `Floor`, and `Components <= 2` filter the queue by map identity, floor, and sparse semantic observations. The `Sample` dropdown jumps directly to any sample in the active filter.
- `Current sample status` in the sidebar assigns the current ROI to `unlabelled`, `in_progress`, `review`, or `completed`; click `Save` to persist it.
- `Previous` and `Next` navigate only within the active status filter.

## Outputs

The dataset contains `labels`, `weights`, `probabilities`, `metadata`, structure/ignore masks, previews, autosaves and logs. Labels use `0=Fog`, `1=Background`, `255=Ignore`; probability is float32 `P_BG`.

Transition hole repair metadata is stored under `transition_hole_repair` in the sample metadata after an applied repair. The repair only changes annotation masks, never RGB ROI images.

## Tests

```powershell
python -m pytest -q annotation_tool\tests tests
```
