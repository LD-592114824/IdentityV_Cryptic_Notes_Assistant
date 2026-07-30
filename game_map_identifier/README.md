# 游戏地图识别与匹配工具

这是一个轻量级 Python 桌面小程序，用于在游戏内打开大地图后，通过屏幕截图和 OpenCV 图像匹配，判断当前局随机到的是 16 张固定地图中的哪一张。

工具只使用本地屏幕截图和图像识别：

- 不读取游戏内存；
- 不注入进程；
- 不绕过反作弊；
- 不自动操作游戏角色；
- 不上传图片或数据到网络。

## 1. 项目结构

    game_map_identifier/
    ├─ README.md
    ├─ requirements.txt
    ├─ config/
    │  ├─ config.json
    │  └─ maps.json
    ├─ assets/
    │  ├─ maps/
    │  │  ├─ full/
    │  │  │  ├─ map_01.png
    │  │  │  ├─ map_02.png
    │  │  │  └─ ...
    │  │  └─ roi/
    │  └─ debug/
    ├─ src/
    │  ├─ __init__.py
    │  ├─ app.py
    │  ├─ config.py
    │  ├─ capture.py
    │  ├─ preprocess.py
    │  ├─ matcher.py
    │  ├─ map_database.py
    │  ├─ gui.py
    │  └─ utils.py
    ├─ tools/
    │  ├─ roi_annotator.py
    │  └─ build_map_database.py
    └─ tests/
       └─ test_matcher.py

## 2. 安装依赖

建议使用 Python 3.10 或更高版本。

    cd game_map_identifier
    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -U pip
    pip install -r requirements.txt

如果你不想创建虚拟环境，也可以直接：

    pip install -r requirements.txt

## 3. 放置地图素材

把 16 张完整地图图片放到：

    assets/maps/full/

默认文件名为：

    map_01.png
    map_02.png
    ...
    map_16.png

如果你的文件名不同，请修改 config/maps.json 中每张地图的 full_image。

示例：

    {
      "map_01": {
        "name": "地图1",
        "full_image": "assets/maps/full/map_01.png",
        "feature_roi": [100, 100, 300, 300]
      }
    }

feature_roi 是完整地图图片里“侧门入口附近特征区域”的坐标，格式为：

    [x, y, w, h]

## 4. 标注 16 张地图的特征 ROI

运行 ROI 标注工具：

    python tools/roi_annotator.py

也可以从指定地图开始：

    python tools/roi_annotator.py --map-id map_08

操作方式：

- 鼠标左键拖拽：框选侧门入口附近特征区域；
- S：保存当前地图 ROI 到 config/maps.json；
- N / 空格 / 回车：下一张地图；
- P / 退格：上一张地图；
- Q / Esc：退出。

标注完成后，建议导出 ROI 检查图：

    python tools/build_map_database.py

导出的图片在：

    assets/maps/roi/

你会看到：

    map_01_roi.png
    map_01_roi_preprocessed.png
    ...

如果预处理图里地图线条很清楚，通常匹配效果会更稳定。

## 5. 设置截图区域

主配置文件在：

    config/config.json

### 模式 A：固定屏幕区域

适合最初调试，也最稳定直接。

    {
      "capture_mode": "fixed_screen_roi",
      "screen_capture_roi": [100, 100, 1200, 800]
    }

含义：

    [屏幕 x, 屏幕 y, 宽度, 高度]

程序会直接截取这个屏幕矩形。

### 模式 B：游戏窗口相对区域

适合游戏窗口会移动，但窗口标题稳定的情况。

    {
      "capture_mode": "window_relative",
      "game_window_title": "游戏窗口标题",
      "window_relative_map_roi": [0, 0, 1200, 800]
    }

程序会查找标题包含 game_window_title 的窗口，然后用窗口左上角坐标加上 window_relative_map_roi 得到截图区域。

如果找不到窗口，程序会提示原因，并尝试退回 screen_capture_roi 固定截图模式。

## 6. 设置当前截图中的特征区域

因为游戏内地图处于迷雾状态，程序不会拿整张截图去硬匹配，而是先从截图里裁剪入口附近区域：

    {
      "current_map_feature_roi": [500, 300, 220, 220]
    }

这个 ROI 是相对于“当前地图截图”的坐标，不是屏幕坐标，也不是完整地图素材坐标。

识别流程是：

1. 截取游戏内地图显示区域；
2. 用 current_map_feature_roi 裁出当前入口附近区域；
3. 对当前 ROI 和 16 张地图模板 ROI 做统一预处理；
4. 计算模板匹配分数；
5. 计算 ORB 特征匹配分数；
6. 综合评分并输出 Top 3。

## 7. 运行程序

    python -m src.app

或：

    python src/app.py

GUI 快捷键：

- F8：截取当前地图并识别；
- F9：保存调试图像；
- Esc：退出。

界面会显示：

- 当前识别结果；
- Top 3 匹配结果和分数；
- 当前截图预览；
- 当前裁剪出的特征区域；
- 最佳匹配模板；
- 状态栏提示窗口查找、截图、识别可靠性。

## 8. 调试图像

如果 config/config.json 中：

    {
      "debug_save": true
    }

每次识别后会自动保存调试图到：

    assets/debug/

包括：

    timestamp_raw_capture.png
    timestamp_current_roi.png
    timestamp_current_preprocessed.png
    timestamp_best_template.png
    timestamp_best_template_preprocessed.png
    timestamp_match_overlay.png

这些图对调参非常关键。优先检查：

- raw_capture 是否正好截到了游戏大地图；
- current_roi 是否正好包含入口图标附近结构；
- current_preprocessed 是否保留了地图线条，而不是只剩大片迷雾或噪声；
- best_template_preprocessed 和当前预处理图是否视觉结构接近。

## 9. 匹配参数

综合评分参数：

    {
      "match_threshold": 0.65,
      "uncertain_gap": 0.08,
      "template_weight": 0.6,
      "feature_weight": 0.4
    }

含义：

- match_threshold：最高分低于该值时，标记为“无法可靠识别”；
- uncertain_gap：第一名和第二名差距小于该值时，标记为“不确定”；
- template_weight：模板匹配分数权重；
- feature_weight：ORB 特征匹配分数权重。

多尺度模板匹配：

    {
      "enable_multiscale": true,
      "scale_min": 0.8,
      "scale_max": 1.2,
      "scale_step": 0.05
    }

如果游戏内地图缩放比例和完整地图素材不完全一致，保留多尺度匹配通常更稳。

ORB 参数：

    {
      "enable_orb": true,
      "orb": {
        "nfeatures": 1200,
        "ratio_test": 0.75,
        "min_good_matches": 8
      }
    }

如果入口附近线条很少、图标遮挡多，可以适当增大 nfeatures，或降低 min_good_matches。

预处理参数：

    {
      "preprocess": {
        "target_size": [220, 220],
        "enable_clahe": true,
        "enable_canny": true,
        "canny_threshold1": 60,
        "canny_threshold2": 160,
        "dark_mask_threshold": 12,
        "enable_binary": false
      }
    }

一般建议：

- 线条不明显：降低 Canny 阈值；
- 噪声太多：提高 Canny 阈值；
- 迷雾背景干扰明显：提高 dark_mask_threshold；
- 当前 ROI 和模板 ROI 尺寸差异大：调整 target_size 或 ROI 大小。

## 10. 常见问题排查

### 启动失败：没有加载到任何地图模板

检查：

- 16 张地图是否放在 assets/maps/full/；
- config/maps.json 的 full_image 路径是否正确；
- 图片格式是否可被 OpenCV 读取；
- feature_roi 是否超出图片范围。

### 截图区域超出屏幕

修改 screen_capture_roi，确保 x + w 不超过屏幕宽度，y + h 不超过屏幕高度。

### 找不到游戏窗口

检查：

- game_window_title 是否是窗口标题的一部分；
- 游戏是否为管理员权限运行。如果是，普通 Python 进程可能无法正确读取窗口信息；
- 暂时改用固定截图区域模式。

### 识别总是不确定

优先看 assets/debug/：

1. 当前截图是否包含地图区域；
2. current_map_feature_roi 是否裁到了入口附近；
3. 16 张地图的 feature_roi 是否都标的是同一个入口附近；
4. 当前 ROI 和模板 ROI 的方向、比例、缩放是否接近；
5. 第一名和第二名视觉上是否本来就很像。

如果 Top 1 经常正确但被标“不确定”，可以适当降低 uncertain_gap，例如 0.05。

如果经常误判，可以提高 match_threshold，例如 0.72。

### 当前地图迷雾太多

入口附近结构显示不足时，任何图像算法都会吃力。可以：

- 等队友或自己多探索一点再识别；
- 扩大 current_map_feature_roi；
- 在完整地图上重新选择差异更明显的 ROI；
- 降低 feature_weight，让模板边缘匹配占比更高。

## 11. 本地验证

运行测试：

    pytest

运行 ROI 导出检查：

    python tools/build_map_database.py

如果地图素材还没放进去，导出检查会提示缺图，这是正常的。

## 实时同比覆盖

完成地图识别和确认后，可按默认热键 `F7`（可在“自定义热键”中修改）开启实时同比覆盖：

实时开关通过 Windows `RegisterHotKey` 注册为系统级热键，程序不在焦点、最小化或游戏获得
前台时仍可触发；如果该按键已被其他程序占用，程序会记录警告并回退到旧按键轮询。

1. 首次 F2 结构定位成功后，按地图和楼层保存完整模板坐标锚点、真实比例、可见结构边界、截图坐标变换、置信度和时间；
2. F7 首帧优先把该锚点投影到当前实时截图，在位置约 ±50 像素、缩放约 ±0.03 内快速匹配；
3. 锚点匹配成功后立即显示覆盖，并以 40 FPS 为目标运行无旋转光流跟踪；
4. 后台以约 10 FPS 做锚点校正；局部连续失败后扩大到位置约 ±150 像素、缩放约 ±0.08，扩大搜索仍失败才执行全局恢复；
5. 每次候选仍必须通过匹配分数和跳变验证，锚点不是永久限制；
6. 路线图按相同平移与缩放覆盖到游戏地图上；
7. 再按一次热键关闭，恢复开启前的常态小抄。

默认按 `F9` 可锁定最近一次可信结构匹配的缩放比例；再次按下解除。锁定后，后台
`micro`、`wide` 和 `global` 校正都只使用一个比例候选，40 FPS 光流也只应用平移，
适合玩家不再缩放游戏地图的使用方式。没有可信定位结果时不会进入锁定状态。

覆盖窗为 Windows 原生分层窗口，置顶但不激活，鼠标点击和滚轮完全穿透，并使用
`WDA_EXCLUDEFROMCAPTURE` 排除自身截图。若系统不支持安全的截图排除，实时模式会明确失败，
不会使用可能产生自捕获的降级窗口。

实时模式只截取 2560×1600 屏幕上的 `[800, 240, 1340, 1110]` 区域；该范围独立于旧识别
和定位截图配置。运行中短暂失败时保留最后可信位置，超过 0.5 秒仍未恢复才隐藏；游戏地图
重新打开并匹配成功后自动恢复。F1、F2、F5 切换布局或楼层时会清空旧的动态变换，并优先
使用对应地图/楼层的首次定位锚点；没有兼容锚点时才从全局匹配开始。

主要独立配置项：

```json
{
  "realtime_overlay_alpha": 0.62,
  "realtime_overlay_reference_screen_size": [2560, 1600],
  "realtime_overlay_capture_roi": [800, 240, 1340, 1110],
  "realtime_overlay_target_fps": 40,
  "realtime_overlay_structure_fps": 10,
  "realtime_overlay_fast_downscale": 0.4,
  "realtime_overlay_freeze_timeout_ms": 500,
  "realtime_overlay_good_frames_to_show": 2,
  "realtime_overlay_scale_min": 1.10,
  "realtime_overlay_scale_max": 1.55
}
```

这些字段不修改原有 `semantic_cv_fixed_scale`、F2/F5 单次定位或常态小抄设置。

## 12. 以 1-Door 作为初始判断重点

如果你每局都会从完整地图中的 1-Door 进入，建议把初始识别 ROI 固定在 1-Door 附近。当前版本默认已经启用：

    {
      "template_roi_key": "door_1_roi"
    }

程序加载每张完整地图时，会优先读取 maps.json 中该地图的 door_1_roi 作为模板区域；如果某张地图暂时没有 door_1_roi，才会退回旧的 feature_roi。

每张地图配置示例：

    {
      "map_01": {
        "name": "地图1",
        "full_image": "assets/maps/full/map_01.png",
        "feature_roi": [100, 100, 300, 300],
        "door_1_roi": [120, 80, 260, 260]
      }
    }

标注 1-Door 区域：

    python tools/roi_annotator.py

这个命令默认标注 door_1_roi。也可以显式指定：

    python tools/roi_annotator.py --roi-key door_1_roi

如果你想编辑旧的通用 feature_roi：

    python tools/roi_annotator.py --roi-key feature_roi

实际使用时，current_map_feature_roi 应该框住游戏实时截图里你从 1-Door 进入后能看到的入口附近结构；door_1_roi 则应该框住完整地图素材里的同一处 1-Door 附近结构。两边 ROI 不要求像素尺寸完全一样，程序会做尺寸归一化和多尺度匹配，但方向、结构范围应尽量一致。

## 13. ???????????

????????????????????????????????????????????????????????

?????

    ??
    -> ???????????????????
    -> ???? CLAHE ??
    -> Canny ????
    -> ????????????
    -> ????????
    -> ?????????

???????

    final_score =
      0.55 * structure_score
    + 0.15 * door_anchor_score
    + 0.20 * template_score
    + 0.10 * feature_score

????? config/config.json?

    "enable_structure_match": true,
    "enable_door_anchor": true,
    "structure_weight": 0.55,
    "door_anchor_weight": 0.15,
    "template_weight": 0.2,
    "feature_weight": 0.1

??/??????????

    "enable_overlay_mask": true,
    "yellow_hue_min": 15,
    "yellow_hue_max": 45,
    "overlay_saturation_min": 70,
    "overlay_value_min": 110

?????? assets/debug ?? current_preprocessed ? best_template_preprocessed?????????????????????????????? overlay_saturation_min ? overlay_mask_dilate????????????????? overlay_saturation_min ??? overlay_inpaint?

## 14. ??????????

??????? screen_capture_roi ? current_map_feature_roi??????

    python tools/screen_roi_picker.py

????????????????

?????

1. ??????????????????????? screen_capture_roi?
2. ??????????????????????1-Door + ?? + ????/????????? current_map_feature_roi?

???

- ????????? ROI
- Enter ? S???????
- R???????
- Esc ? Q???

??????????

    python tools/screen_roi_picker.py --monitor 2

??????????????

    python tools/screen_roi_picker.py --only-feature

????????????????

    python tools/screen_roi_picker.py --only-screen

## 15. ????????

?????????????????? + ???? + ?????????? ROI ??????????????????????? ROI ???????????????????????????

??????? partial_structure_score?

    ????????????????????? door_1_roi

?????????/AI ???????????????????????????????????????????????????

???????

    final_score =
      0.80 * partial_structure_score
    + 0.10 * structure_score
    + 0.05 * template_score
    + 0.03 * feature_score
    + 0.02 * door_anchor_score

???????????????? partial_structure_weight ???????????????????? structure_weight ? template_weight?

## 16. 早期识别推荐：标注 door_1_corridor_roi

如果目标是在“从 1-Door 进门后走一小段”就尽快判断完整地图，模板 ROI 不建议框太大。

推荐新增并使用：

```json
"door_1_corridor_roi": [x, y, w, h]
```

这个 ROI 应该框住：

- 侧门图标；
- 进门后的第一段走廊；
- 第一个岔口、拐角或能区分地图的墙体结构；
- 尽量少量的周边结构。

尽量不要框入：

- 远处房间；
- 宝藏/容器等大图标；
- 黄色路线、黄色文字；
- 当前进门一小段时游戏内还不会显示的大片结构。

当前程序已默认使用：

```json
"template_roi_key": "door_1_corridor_roi"
```

如果某张地图暂时没有 `door_1_corridor_roi`，会按配置回退到：

```json
"template_roi_fallback_keys": ["door_1_roi", "feature_roi"]
```

标注命令：

```bash
python tools/roi_annotator.py --roi-key door_1_corridor_roi
```

检查哪些地图还没标注：

```bash
python tools/check_corridor_rois.py
```

导出当前实际使用的模板 ROI 供检查：

```bash
python tools/build_map_database.py
```

