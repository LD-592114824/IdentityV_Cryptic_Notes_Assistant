# 工程目录说明

```text
IdentityV_Cryptic_Notes_Assistant/
|-- README.md
|-- docs/
|   |-- ALGORITHMS.md
|   `-- PROJECT_STRUCTURE.md
|-- game_map_identifier/
|   |-- run_app.py
|   |-- src/
|   |-- tests/
|   |-- tools/
|   |-- config/
|   |-- models/
|   `-- assets/
`-- game_map_localizer/
    |-- localize_frame.py
    |-- preprocess_templates.py
    |-- src/
    |-- tests/
    |-- tools/
    |-- templates/
    `-- player_marker_yolo_runs/.../best_opset12.onnx
```

## `game_map_identifier`

- `src/gui.py`：主窗口、小抄、全局快捷键、识别/定位状态机、虚像窗口和定位器 worker 协议。
- `src/cnn_classifier.py`：PyTorch 训练模型与 OpenCV DNN ONNX 推理封装。
- `src/capture.py`, `src/location_capture.py`：Windows 屏幕和地图 ROI 捕获。
- `src/scale_store.py`：按地图/楼层/分辨率管理确认 scale。
- `src/alignment.py`, `src/structure_registration.py`：传统锚点与结构配准辅助逻辑。
- `models/map_cnn.onnx`：F8 布局分类模型。
- `assets/clean_templates`：干净的一楼/二楼语义模板。
- `assets/entry_templates`：入口结构小抄图。
- `assets/route_maps`：用于虚像渲染的一楼/二楼路线图。
- `assets/route_maps_zhanshi`：展示型路线图。
- `config/config.json`：主运行配置，发布版本使用相对路径。

## `game_map_localizer`

- `src/color_segmenter.py`：HSV 语义分割、可靠背景/未知区域建模。
- `src/masked_matcher.py`：候选生成、语义评分、双向方向 Chamfer 和候选重排。
- `src/template_preprocessor.py`：模板预处理与缓存加载。
- `src/overlay_affine_refiner.py`：受限 RANSAC 仿射微调。
- `src/icon_detector.py`：玩家标记检测。
- `src/coordinate_mapper.py`：ROI、模板和路线图坐标变换。
- `localize_frame.py`：单帧定位入口和常驻 worker 协议。
- `templates/raw`：定位器的原始模板入口。
- `templates_processed`：可再生缓存，已在 `.gitignore` 中排除。

## 不进入版本控制的内容

- PyInstaller 的 `build/`、`dist/` 和 `_internal/`。
- 用户截图、ROI、调试图、日志和离线回放目录。
- 用户确认的 scale 和点击记录。
- PyTorch 训练 checkpoint、训练运行目录和重复模型。
- 预处理模板缓存；可通过 `preprocess_templates.py` 重建。

## 模型与资产

仓库保留运行必需的 ONNX 模型，不保留重复的 `.pt` checkpoint。地图模板和路线图是算法运行输入，不是源代码；公开仓库前应确认这些素材和训练数据的分发授权。
