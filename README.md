# IdentityV Cryptic Notes Assistant

Desktop tooling for recognizing Identity V Cryptic Notes map layouts and
displaying mapped player locations. The repository contains the main desktop
application and its OpenCV-based localization companion.

## Repository Layout

- `game_map_identifier/`: main application, CNN map-layout recognition,
  capture workflow, map configuration, and developer tools.
- `game_map_localizer/`: OpenCV semantic-CV localizer, processed templates,
  YOLO ONNX player-marker detector, and localization tools.

## Runtime Design

- F8 map recognition uses a ResNet-18 model exported to ONNX and OpenCV DNN.
- Player marker detection uses YOLO ONNX and OpenCV DNN.
- The localization executable is independent of a user-installed Python,
  PyTorch, or Ultralytics environment.
- The 22-class CNN intentionally recognizes layouts `map_01` through
  `map_22`; ambiguous full layouts are selected manually in the application.

## Development Setup

```powershell
cd game_map_identifier
.\.venv-cnn\Scripts\python.exe -m pip install -r requirements.txt
python run_app.py
```

The localizer can be run independently for development:

```powershell
cd game_map_localizer
..\game_map_identifier\.venv-cnn\Scripts\python.exe localize_frame.py --help
```

The ONNX files are stored with Git LFS. After cloning, ensure LFS content is
present before running the applications:

```powershell
git lfs install
git lfs pull
```

## Repository Policy

Source code, configuration, active ONNX models, processed localization
templates, and tests are versioned. Developer virtual environments, packaged
Windows releases, debug output, captured game screenshots, calibration
sessions, and historical checkpoints are intentionally excluded.

Game images and related assets remain the property of their respective owners.
This repository is an unofficial developer project and is not affiliated with
NetEase Games.
