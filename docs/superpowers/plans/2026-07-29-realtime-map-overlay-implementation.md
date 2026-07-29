# 游戏地图实时同比覆盖实施计划

日期：2026-07-29
设计规格：`docs/superpowers/specs/2026-07-29-realtime-map-overlay-design.md`
目标分支：从 `codex/realtime-map-overlay-design` 继续实施

## 实施原则

- 每个阶段先写失败测试，再实现最小功能。
- 不把跟踪算法和原生窗口继续堆入 `game_map_identifier/src/gui.py`。
- 保持现有 `localize` worker 操作、F2/F5 单次定位和 `CheatSheetWindow` 行为兼容。
- 新跟踪路径正常帧不落盘；失败诊断按配置保存。
- 每个阶段形成可独立回滚的提交。
- Windows 原生行为与纯算法分离，确保大部分测试可在无桌面环境运行。

## 阶段 0：建立基线

### 修改

不改源码。

### 操作

1. 确认工作树仅包含已批准的规格和计划。
2. 创建或复用隔离开发环境，并安装两个工程的运行/测试依赖：

   ```powershell
   python -m venv game_map_identifier/.venv-cnn
   game_map_identifier/.venv-cnn/Scripts/python.exe -m pip install -r game_map_identifier/requirements.txt
   game_map_identifier/.venv-cnn/Scripts/python.exe -m pip install -r game_map_localizer/requirements.txt
   ```

3. 运行主程序现有测试：

   ```powershell
   Push-Location game_map_identifier
   .\.venv-cnn\Scripts\python.exe -m pytest tests -q
   Pop-Location
   ```

4. 对定位器核心模块执行导入和编译检查：

   ```powershell
   game_map_identifier/.venv-cnn/Scripts/python.exe -m compileall -q game_map_localizer/src game_map_localizer/localize_frame.py
   ```

5. 记录当前测试环境中因 LFS 模型或桌面依赖导致的预期跳过/失败，不通过修改功能代码掩盖环境问题。

当前计划编写环境的系统 Python 3.12 未安装 `pytest`，因此尚未取得自动化测试基线；`compileall` 已通过。实施阶段必须先完成上述隔离环境安装，再把测试结果作为基线提交说明的一部分。

### 完成条件

- 已有测试结果被记录；
- 没有未解释的基线失败。

## 阶段 1：统一捕获几何和路线坐标变换

### 新增文件

- `game_map_identifier/src/route_transform.py`
- `game_map_identifier/tests/test_route_transform.py`

### 修改文件

- `game_map_identifier/src/location_capture.py`
- `game_map_identifier/tests/test_location_capture.py`

### 测试先行

为以下行为编写测试：

1. `CaptureGeometry` 正确保存：
   - 屏幕截图矩形；
   - 地图 ROI 在截图内的位置；
   - 地图 ROI 的屏幕原点；
   - 参考分辨率和目标分辨率。
2. 固定 ROI 与全屏参考缩放模式均返回正确屏幕原点。
3. 将现有三类路线校准转成 3×3 矩阵：
   - 直接坐标；
   - 按模板与路线图尺寸缩放；
   - 现有 2×3 仿射覆盖。
4. 路线图坐标经过模板裁剪偏移、观测裁剪偏移和定位比例后，映射到预期屏幕点。
5. 奇异或不完整校准返回明确错误，不生成猜测矩阵。
6. 固定素材仿射可存在轻微旋转/错切，但实时定位变换仅包含等比例缩放和平移。

### 实现

1. 在 `location_capture.py` 中新增不可变 `CaptureGeometry`。
2. 新增兼容接口，使现有调用仍能取得原三元组；实时调用取得几何对象。
3. 在 `route_transform.py` 中实现：

   ```python
   build_template_from_route_matrix(...)
   compose_screen_from_route_matrix(...)
   transform_points(...)
   validate_invertible_matrix(...)
   ```

4. 按 `gui.py` 当前行为实现相同的路线坐标配置语义；阶段 8 再把 GUI 调用切换到这个共享模块，避免早期改动现有运行路径。

### 验证

```powershell
Push-Location game_map_identifier
.\.venv-cnn\Scripts\python.exe -m pytest tests/test_location_capture.py tests/test_route_transform.py -q
Pop-Location
```

### 提交

```text
Add route-to-screen transform primitives
```

## 阶段 2：为定位器增加无落盘帧 API

### 新增文件

- `game_map_localizer/tests/test_localize_array.py`

### 修改文件

- `game_map_localizer/localize_frame.py`
- `game_map_localizer/src/template_preprocessor.py`

### 测试先行

1. `localize_array()` 接收内存 BGR 图像并返回与 `localize_image()` 相同的核心结果字段。
2. 传入已缓存模板时不再次读取模板文件。
3. `save_debug=False` 时不创建输出目录、PNG 或 `result.json`。
4. `localize_image()` 继续保持旧命令行行为和调试输出。
5. 缺失/空图像、非法配置和不存在地图返回明确异常。

### 实现

1. 把 `localize_image()` 的计算主体提取为：

   ```python
   localize_array(
       cfg: dict,
       screenshot: np.ndarray,
       map_id: str,
       *,
       template: ProcessedTemplate | None = None,
       save_debug: bool = False,
       output_dir: Path | None = None,
   ) -> dict
   ```

2. `localize_image()` 只负责读取配置/图片、调用 `localize_array()` 和保持现有落盘/控制台行为。
3. 模板加载支持由实时会话缓存并传入。

### 验证

```powershell
Push-Location game_map_localizer
..\game_map_identifier\.venv-cnn\Scripts\python.exe -m pytest tests/test_localize_array.py -q
..\game_map_identifier\.venv-cnn\Scripts\python.exe -m compileall -q .
Pop-Location
```

### 提交

```text
Add in-memory localization API
```

## 阶段 3：实现全局捕获和局部跟踪会话

### 新增文件

- `game_map_localizer/src/realtime_tracker.py`
- `game_map_localizer/tests/test_realtime_tracker.py`

### 修改文件

- `game_map_localizer/src/masked_matcher.py`

### 测试先行

使用小型合成语义掩膜验证：

1. 首帧在宽比例范围内找回已知平移和缩放。
2. 已有可信结果时只生成局部比例候选。
3. 空间响应只保留上一位置附近窗口。
4. 小幅缩放和平移连续帧能稳定跟随。
5. 超过最大合理跳变的局部结果被拒绝并请求全局捕获。
6. 有效结构不足时返回 `not_visible`。
7. 低分、候选间隔过小或边界越界时返回 `lost`，不覆盖最后可信结果。
8. 地图或楼层变化会清空模板和上一变换状态。
9. 实时配置不会修改调用方的 `semantic_cv_fixed_scale` 或配置字典。

### 实现

1. 新增：

   ```python
   @dataclass(frozen=True)
   class TrackingHint:
       position: tuple[float, float]
       scale: float
       position_radius: int
       scale_radius: float
       scale_step: float

   @dataclass(frozen=True)
   class TrackingResult:
       status: Literal["acquired", "tracked", "lost", "not_visible"]
       position: tuple[float, float] | None
       scale: float | None
       score: float
       score_gap: float
       visible_pixels: int
       observation_bbox: tuple[int, int, int, int] | None
   ```

2. 扩展 `match_single_frame()`，接受可选比例候选和空间搜索窗口；默认参数保持旧行为。
3. `RealtimeTrackerSession` 缓存模板与配置，并在全局/局部模式间切换。
4. 局部跟踪失败只返回状态，不在定位器内部做 UI 迟滞。

### 验证

```powershell
Push-Location game_map_localizer
..\game_map_identifier\.venv-cnn\Scripts\python.exe -m pytest tests/test_realtime_tracker.py -q
..\game_map_identifier\.venv-cnn\Scripts\python.exe -m pytest tests -q
Pop-Location
```

### 提交

```text
Add local-search realtime tracker
```

## 阶段 4：扩展持久化 worker 协议

### 新增文件

- `game_map_identifier/src/realtime_tracking_client.py`
- `game_map_identifier/tests/test_realtime_tracking_client.py`
- `game_map_localizer/tests/test_worker_tracking_protocol.py`

### 修改文件

- `game_map_localizer/localize_frame.py`

### 协议

保留现有逐行 JSON 协议，并增加：

```json
{"operation":"track_start","session_id":"...","map_id":"map_01_1st","config":{...}}
{"operation":"track_frame","session_id":"...","frame_id":12,"image_png_base64":"..."}
{"operation":"track_stop","session_id":"..."}
```

第一版帧传输使用内存 PNG：

- `cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])`；
- Base64 只走持久化管道，不写磁盘；
- 若目标机器基准测试无法达到 5–6 次/秒，再把编码器替换为长度前缀二进制传输；客户端接口不变。

### 测试先行

1. `track_start` 创建会话并缓存模板。
2. `track_frame` 拒绝未知或已停止会话。
3. PNG 帧编码/解码保持形状和颜色。
4. 返回结果包含 `session_id`、`frame_id` 和最小跟踪字段。
5. 旧 `warmup`、`localize` 和 `shutdown` 协议继续通过。
6. 客户端超时会终止并重启 worker 一次。
7. 停止后的迟到响应被 session/frame 标识丢弃。
8. 同一时刻只有一个帧请求在途。

### 实现

1. worker 维护最多一个活动实时会话。
2. `RealtimeTrackingClient` 独立封装 worker 启动、帧编码、异步响应、停止和重启；到阶段 8 才接入 GUI。
3. 正常跟踪响应不包含调试路径或大图像。
4. 首次失败或状态转换时按配置保存最小诊断信息。

### 验证

```powershell
Push-Location game_map_localizer
..\game_map_identifier\.venv-cnn\Scripts\python.exe -m pytest tests/test_worker_tracking_protocol.py -q
Pop-Location
Push-Location game_map_identifier
.\.venv-cnn\Scripts\python.exe -m pytest tests/test_realtime_tracking_client.py -q
Pop-Location
```

在本机额外记录 100 帧编码、管道往返和匹配耗时的 P50/P95。

### 提交

```text
Add persistent realtime tracking protocol
```

## 阶段 5：实现变换迟滞和平滑

### 新增文件

- `game_map_identifier/src/transform_stabilizer.py`
- `game_map_identifier/tests/test_transform_stabilizer.py`

### 测试先行

1. 平移与等比例缩放独立平滑。
2. 时间间隔变化时保持近似一致的响应。
3. 正常小步变化被平滑。
4. 经过全局确认的大幅真实变化快速跟随。
5. 不合理单帧跳变返回 `reacquire=True`。
6. 低置信度输入不改变最后可信输出。
7. reset 后不泄漏上一地图状态。
8. 输出矩阵不包含实时旋转或错切。

### 实现

使用时间相关指数平滑，输出：

```python
StabilizedTransform(
    position=(x, y),
    scale=s,
    reacquire=False,
)
```

平滑器只处理已经通过质量门限的定位结果。

### 验证

```powershell
Push-Location game_map_identifier
.\.venv-cnn\Scripts\python.exe -m pytest tests/test_transform_stabilizer.py -q
Pop-Location
```

### 提交

```text
Add realtime transform stabilization
```

## 阶段 6：实现 Windows 原生透明覆盖窗

### 新增文件

- `game_map_identifier/src/tracked_map_overlay.py`
- `game_map_identifier/tests/test_tracked_map_overlay.py`

### 测试先行

把纯图像/几何逻辑与 Win32 调用分开测试：

1. 路线图正确转换为预乘 Alpha BGRA。
2. 地图投影外 Alpha 为 0。
3. 全局透明度只影响 Alpha，不改变几何。
4. 组合矩阵将路线图投影到预期包围框。
5. 空或屏幕外投影安全隐藏。
6. Win32 后端收到正确的置顶、无激活和穿透样式参数。
7. `show/update/hide/destroy` 可重复调用且幂等。

### 实现

1. `OverlayFrameComposer`：
   - 读取路线图；
   - 应用 `H_screen_from_route`；
   - 只生成最小屏幕包围区域；
   - 输出预乘 Alpha BGRA。
2. `Win32LayeredOverlay`：
   - `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`；
   - `UpdateLayeredWindow`；
   - `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`；
   - 不进入任务栏、不抢焦点。
3. 自捕获能力探测失败时返回明确兼容性错误，不创建会拦截操作的降级窗口。

### 验证

```powershell
Push-Location game_map_identifier
.\.venv-cnn\Scripts\python.exe -m pytest tests/test_tracked_map_overlay.py -q
Pop-Location
```

Windows 手工检查：

- 鼠标点击、拖动、滚轮穿透；
- 游戏焦点不变化；
- 覆盖层不进入 mss 截图；
- 反复开启/关闭无残留窗口。

### 提交

```text
Add click-through tracked map overlay
```

## 阶段 7：实现实时模式状态控制器

### 新增文件

- `game_map_identifier/src/realtime_overlay_controller.py`
- `game_map_identifier/tests/test_realtime_overlay_controller.py`

### 测试先行

用 fake capture、fake tracker、fake overlay 和 fake cheatsheet 验证：

1. `NORMAL -> ACQUIRING -> TRACKING`。
2. 首次捕获失败恢复常态悬浮窗。
3. 连续两帧可信才显示。
4. 单帧失败保持最后可信结果。
5. 连续三帧失败隐藏并进入 `PAUSED_NOT_VISIBLE`。
6. 地图恢复后自动重新捕获。
7. 暂停时不自动显示常态悬浮窗。
8. 再按热键停止并恢复常态悬浮窗快照。
9. 楼层/布局/地图变化使旧结果失效并重新捕获。
10. 停止后的迟到结果因 generation 不匹配被丢弃。
11. 同时最多处理一帧，忙碌时不积压。
12. worker 连续失败后停止并恢复常态悬浮窗。
13. shutdown 释放定时任务、worker 和原生窗口。

### 实现

1. 实现规格中的五状态状态机。
2. 捕获与 worker 调用放入单后台线程。
3. UI 更新通过 Tk `after()` 回到主线程。
4. 实现 `CheatSheetSnapshot`；退出时恢复旧状态或当前新上下文内容。
5. 控制器只依赖小接口，不直接访问 Tk 控件内部。

### 验证

```powershell
Push-Location game_map_identifier
.\.venv-cnn\Scripts\python.exe -m pytest tests/test_realtime_overlay_controller.py -q
Pop-Location
```

### 提交

```text
Add realtime overlay state controller
```

## 阶段 8：接入 GUI、热键和配置

### 修改文件

- `game_map_identifier/src/gui.py`
- `game_map_identifier/config/config.json`
- `game_map_identifier/tests/test_fixed_roi_startup.py`
- 新增 `game_map_identifier/tests/test_realtime_gui_wiring.py`

### 测试先行

1. `HOTKEY_DEFAULTS` 包含 `toggle_realtime_overlay=F7`。
2. 自定义热键对话框显示新动作并阻止冲突。
3. 全局轮询只在按键上升沿切换一次。
4. 主界面按钮与控制器状态同步。
5. 已确认地图、楼层和路线布局正确组装成 `TrackingContext`。
6. 重新识别、确认、楼层切换和布局切换通知控制器。
7. 人工选图期间不能启动实时覆盖。
8. `_shutdown_application()` 先关闭实时控制器，再停止原 worker 和 Tk。
9. 缺少所有新增配置字段时仍可按默认值启动旧配置。

### 实现

1. 增加热键常量和中文标签。
2. 在工具栏增加“实时同比覆盖”按钮及状态文字。
3. 创建控制器并转发必要上下文事件。
4. 把 `gui.py` 中路线校准解析的可复用部分迁移到 `route_transform.py`，保留兼容包装方法。
5. 新增配置项，不改写现有固定比例和常态小抄设置。

### 验证

```powershell
Push-Location game_map_identifier
.\.venv-cnn\Scripts\python.exe -m pytest tests/test_fixed_roi_startup.py tests/test_realtime_gui_wiring.py -q
.\.venv-cnn\Scripts\python.exe -m pytest tests -q
Pop-Location
```

### 提交

```text
Wire realtime overlay into the desktop app
```

## 阶段 9：打包和端到端验证

### 修改文件

- `game_map_identifier/GameMapIdentifier.spec`
- `game_map_localizer/GameMapLocalizer.spec`
- `game_map_identifier/README.md`
- `game_map_localizer/README.md`
- 必要时更新两个 `requirements.txt`

### 操作

1. 把新增模块加入 PyInstaller 分析和隐藏导入。
2. 确认不新增 SIFT、scikit-learn 或第三方配准依赖。
3. 构建两个 Windows 便携程序。
4. 使用本地真实调试截图进行：
   - 不同缩放与平移；
   - 一楼/二楼；
   - 地图关闭/重开；
   - 布局切换；
   - 自捕获检查。
5. 在至少两种支持分辨率下检查坐标。
6. 采集性能：
   - 捕获耗时；
   - 编码/传输耗时；
   - 分割和匹配耗时；
   - 覆盖渲染耗时；
   - 端到端 P50/P95；
   - 丢帧数量。
7. 若 PNG 管道使稳态低于 5 次/秒，只替换 `RealtimeTrackingClient`/worker 的帧编解码传输层，不改控制器和跟踪算法。

### 验收

- 预热后首次覆盖通常在 2 秒内；
- 稳态 5–6 次/秒且无请求积压；
- 缩放或平移后通常 300 ms 内更新；
- 人工控制点典型误差约 10 像素以内；
- 三个坏帧左右隐藏；
- 地图重开自动恢复；
- 关闭实时模式立即恢复常态悬浮窗；
- 覆盖完全穿透、不抢焦点、不进入自身截图；
- 全部自动化测试通过；
- 便携版无需开发环境即可运行。

### 提交

```text
Package and document realtime map overlay
```

## 最终验证命令

```powershell
Push-Location game_map_identifier
.\.venv-cnn\Scripts\python.exe -m pytest tests -q
.\.venv-cnn\Scripts\python.exe -m compileall -q src
Pop-Location
Push-Location game_map_localizer
..\game_map_identifier\.venv-cnn\Scripts\python.exe -m pytest tests -q
..\game_map_identifier\.venv-cnn\Scripts\python.exe -m compileall -q src localize_frame.py
Pop-Location
git diff --check
git status --short
```

## 回滚边界

每个阶段单独提交。出现问题时可按以下层级回滚：

1. GUI 接线和默认配置；
2. 状态控制器；
3. 原生覆盖窗；
4. worker 实时协议；
5. 局部跟踪算法；
6. 纯坐标变换基础。

由于现有单次 `localize` 协议和常态小抄窗不被删除，回滚实时功能不会破坏原有识别与定位流程。
