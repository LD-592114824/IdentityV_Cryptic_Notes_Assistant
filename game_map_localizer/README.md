# game_map_localizer

独立的传统计算机视觉地图定位工程。它不读取游戏内存、不注入、不自动操作，只处理截图。

核心流程：

1. 外部 CNN 或其它模块给出当前 `map_id`。
2. 本工程从截图裁剪地图 ROI。
3. 屏蔽动态图标和 UI 干扰。
4. 提取走廊、房间、可见区域、结构边缘。
5. 在对应完整模板上做多尺度 masked template matching。
6. 用 edge/chamfer score 重排 top-k 候选。
7. 将玩家图标 ROI 坐标映射到模板坐标。
8. 单帧低置信度时交给上层或粒子滤波继续融合。

## 目录

```text
game_map_localizer/
├── config.yaml
├── main.py
├── preprocess_templates.py
├── localize_frame.py
├── src/
├── templates/raw/
├── templates_processed/
├── samples/
└── outputs/
```

## 安装依赖

```powershell
cd D:\Codex\2026-06-23\python-opencv-16-1-16-16\game_map_localizer
python -m pip install -r requirements.txt
```

也可以直接使用旧工程的虚拟环境：

```powershell
D:\Codex\2026-06-23\python-opencv-16-1-16-16\game_map_identifier\.venv-cnn\Scripts\python.exe -m pip install -r requirements.txt
```

## 准备模板

把完整地图模板复制到：

```text
templates/raw/
```

文件名会作为 `map_id`，例如：

```text
templates/raw/map_05_2nd.png
```

## 预处理模板

```powershell
python preprocess_templates.py --config config.yaml
```

输出在：

```text
templates_processed/<map_id>/
```

包含：

- `corridor_mask.png`
- `room_mask.png`
- `map_mask.png`
- `edge_mask.png`
- `yellow_door_mask.png`
- `distance_transform.npy`
- `meta.json`

## 单张截图定位

```powershell
python localize_frame.py --config config.yaml --image samples\current.png --map-id map_05_2nd
```

或使用统一入口：

```powershell
python main.py localize --config config.yaml --image samples\current.png --map-id map_05_2nd
```

每次运行会在 `outputs/` 下生成一组调试文件：

- 原始 ROI
- corridor mask
- room mask
- visible mask
- edge mask
- ignore mask
- 玩家候选图
- top-k 候选和最终玩家位置图
- `result.json`

## 配置重点

`config.yaml` 中最重要的配置：

- `map_roi`: 固定地图 ROI。为 `null` 时使用整张截图。
- `scale_min / scale_max / scale_step`: 多尺度搜索范围。
- `top_k`: 输出候选数量。
- `corridor_weight / room_weight / edge_weight / door_weight`: 匹配权重。
- `player_is_map_center`: 如果游戏地图固定以玩家为中心，可以设为 `true`。
- `colors`: HSV 颜色阈值。
- `icon_filter`: 动态图标和玩家图标过滤参数。

默认权重：

```text
corridor 0.45
room     0.30
edge     0.20
door     0.05
```

黄色门点只作为低权重辅助。如果当前截图里的 yellow door mask 面积过小，程序会自动把门权重降为 0。

## 接入实时截图或现有 CNN

推荐接入方式：

1. 现有 CNN 程序确认当前 `map_id`。
2. 游戏地图打开时截取 ROI。
3. 调用 `localize_frame.localize_image(config, image, map_id)`。
4. 若 `low_confidence=true`，不要直接跳点，交给粒子滤波或等待下一次地图打开。

粒子滤波类在：

```text
src/particle_filter.py
```

可用方法：

- `reset`
- `predict`
- `predict_without_observation`
- `update_by_observation`
- `relocalize`
- `estimate`

## 持久实时跟踪协议

`localize_frame.py --worker` 保留原有 `warmup`、`localize`、`shutdown` 操作，并增加：

```json
{"operation":"track_start","session_id":"...","map_id":"map_01_1st","config":{}}
{"operation":"track_frame","session_id":"...","frame_id":1,"image_shared_memory":{"name":"...","shape":[1110,1340,3],"dtype":"|u1","nbytes":4462200},"tracking_hint":{"position":[10,46],"scale":0.54},"search_mode":"micro"}
{"operation":"track_stop","session_id":"..."}
```

实时帧优先使用 Windows 共享内存传输；标准输入只传递共享内存元数据、帧号和搜索提示，
旧 PNG/Base64 字段保留为兼容回退，不写入磁盘。会话会缓存预处理模板；若上层提供首次定位
锚点，首帧会用“完整模板坐标 → 当前截图绝对坐标”变换执行多尺度 `micro` 搜索。局部连续
失败后依次进入 `wide` 和 `global`；没有锚点时直接从 `global` 开始。正常纠偏使用光流预测
位置继续执行 `micro` 搜索。`tracking_hint.locked_scale` 存在时，所有搜索层级只生成该
单一比例候选，搜索层级只扩大位置范围。
返回状态为 `acquired`、`tracked`、`lost` 或 `not_visible`，上层负责冻结、隐藏和自动恢复。

也可在 Python 内直接调用 `localize_array(cfg, screenshot, map_id, save_debug=False)`。
传入缓存的 `ProcessedTemplate` 时不会重复读取模板，`save_debug=False` 时不会创建输出目录。

## 从现有工程复用的经验

这个工程是独立入口，但吸收了旧工程中已经验证过的经验：

- Windows 中文路径安全读写图片；
- 固定 ROI 裁剪；
- 黄色玩家图标检测不再按最大面积，而是按圆度、宽高比、亮度、饱和度综合评分；
- 动态图标会进入 `ignore_mask`，避免参与结构匹配。

