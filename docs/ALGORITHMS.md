# 算法实现说明

本文描述当前 V4.3 源码实际执行的识别与定位算法。参数以 `game_map_identifier/config/config.json` 和 `game_map_localizer/config.yaml` 为准。

## 1. 布局识别

### 输入

主程序通过 Windows 屏幕捕获获取游戏地图，并按配置裁剪 CNN 识别 ROI。模型元数据位于 `game_map_identifier/models/map_cnn_info.json`：

- 网络：ResNet-18
- 输入：`192 x 128`
- 推理：OpenCV DNN + ONNX
- 标签：`map_01` 至 `map_22`
- 归一化：使用元数据内保存的 RGB mean/std

CNN 输出经过 softmax 得到各布局置信度。默认 `cnn_only_mode=true`，因此运行时不依赖历史截图样本库。旧的模板、颜色、SSIM、ORB 和深度特征匹配函数仍保留，供训练数据整理、诊断和回归使用。

### 易混淆布局

目前人工确认组为：

- `map_01`, `map_18`
- `map_04`, `map_16`, `map_20`, `map_21`

程序从包根目录下的 `assets/entry_templates` 按数字前缀解析图片，不依赖进程当前工作目录。

## 2. 模板预处理

`game_map_localizer/src/template_preprocessor.py` 对一楼/二楼干净模板执行与观测一致的语义分割，保存：

- `corridor_mask`
- `room_mask`
- `map_mask`
- `edge_mask`
- `yellow_door_mask`
- `stair_mask`
- `distance_transform`
- 裁剪偏移和模板元数据

预处理结果是可再生缓存，因此不纳入 Git；运行发布包可预先生成它们。

## 3. 观测语义分割

`color_segmenter.py` 只从当前地图 ROI 提取结构证据：

1. HSV 范围提取蓝灰色走廊、棕色房间和黄色门。
2. 闭运算/开运算清理离散噪声。
3. 从 `map_mask = corridor OR room` 计算 Canny 边缘。
4. 从中性条纹边缘提取楼梯候选。
5. 在结构附近的深色区域推断 `known_background_mask`。
6. 把其余不可确认区域标为 `unknown_mask`，避免把迷雾错误当成空白结构。

静态忽略区域用于排除游戏 UI；动态玩家掩膜可在玩家检测完成后追加，而不重复 HSV 分割。

## 4. 候选生成

对每个待评估 scale，观测掩膜按最近邻缩放。走廊和房间分别通过带掩膜的 `cv2.matchTemplate(..., TM_CCORR_NORMED)` 生成密集响应。

阶段一分数由配置权重组合：

```text
S_stage1 = wc * S_corridor
         + wr * S_room
         + we * S_edge
         + wd * S_door
         + ws * S_stair
```

程序在响应矩阵中做局部非极大值抑制，保留 `candidate_pool_size` 个空间分离的候选。双向复核只对候选执行，不为整张响应矩阵计算昂贵的反向距离。

如果已有用户确认的 scale，则只搜索固定 scale；否则按当前 ROI 与参考 ROI 的分辨率倍率预测范围，执行粗搜索、细化和必要时的宽范围回退。

## 5. 双向方向 Chamfer

边缘法线角度对 π 取模，再量化为 4 个无向 45 度桶。模板方向距离场会缓存，观测方向距离场每帧构建一次。

对候选位置 `p`：

- 正向：观测边缘查询模板同方向距离场，得到观测是否被模板解释。
- 反向：可靠视野内的模板边缘查询观测同方向距离场，得到模板结构是否在观测中出现。
- 距离截断到 `geometric_review_max_distance`，并按 `trim_ratio` 去除最差尾部。
- `hit_distance` 内的点分别计算 edge precision 和 recall，再计算 F1。

方向 Chamfer 分数为：

```text
S_directional = F1 * exp(-(alpha * d_forward + (1-alpha) * d_reverse) / d_max)
```

这比单向 Chamfer 更能排除“局部走廊恰好对齐，但完整布局不一致”的候选。

## 6. 语义一致性与多余结构惩罚

走廊标签为 1、房间标签为 2。只在 `valid_mask` 内比较观测和模板：

- 已观测结构参与标签一致性计算。
- 模板结构覆盖可靠已知背景时计为多余结构。
- 未知迷雾不作为负证据。

语义一致性使用类似 Dice 的归一化：

```text
S_semantic = 2 * exact_structure / (observed_structure + template_structure)
```

同时记录 `semantic_extra_structure_rate`，用于诊断模板额外结构比例。

几何复核分数：

```text
S_review = normalize(ws * S_semantic + wd * S_directional)
```

最终候选分数：

```text
S_final = (1-strength) * S_stage1 + strength * S_review
```

当前 GUI 每次 F2/F5 都调用 `enforce_semantic_cv_geometric_review`，强制：

- `geometric_review_enabled = true`
- `reuse_early_structure_match_for_fixed_scale = false`
- `semantic_cv_fast_fixed_scale_mode = false`
- `early_structure_overlay_enabled = false`

因此不会把未经双向复核的结构预览当作最终虚像结果。

## 7. YOLO 玩家色标检测与路线图映射

当前发布配置使用 OpenCV DNN 后端加载 `best_opset12.onnx`，因此运行用户包不需要
安装 PyTorch 或 Ultralytics。模型输入为正方形 letterbox 图像，输出经置信度阈值和
NMS 筛选后，按类别映射为 `player_1` 至 `player_4`。每个检测框中心及框面积会被
保留，主玩家由 `primary_player_id`（默认 `1`）选择；所有玩家框的并集同时形成
可供诊断或实验配置使用的动态玩家掩膜。当前 V4.3 的前期和最终结构路径均明确跳过
动态玩家忽略掩膜，玩家检测不会改变结构对齐结果。

坐标变换分三步：

1. 玩家框中心从当前截图 ROI 坐标通过定位结果 `top_left + point * scale` 转到干净模板坐标。
2. 根据地图编号、楼层和路线图版本读取对应的模板到路线图仿射矩阵；没有专用矩阵时使用裁剪框或比例缩放回退。
3. GUI 将路线图坐标绘制到透明鼠标穿透窗口，并随路线虚像一起显示玩家标记。

结构定位可以先完成并发布虚像，玩家检测随后独立执行；玩家位置不参与虚像初始对齐的
几何求解，只负责路线图上的实时标记。

## 8. 受限仿射微调

`overlay_affine_refiner.py` 使用观测边缘点和模板最近边缘对应关系，迭代执行 RANSAC `estimateAffine2D`。这个矩阵只用于虚像渲染，不修改定位候选本身。

只有满足以下条件才接受微调：

- 有足够的对应点和 RANSAC 内点；
- 中位边缘距离改善超过阈值；
- 仿射线性部分的奇异值变化不超过限制；
- 参考锚点位移不超过限制。

若拒绝，则安全回退到原始 scale + translation。

## 9. Scale 生命周期

scale 键由布局、楼层和 ROI 分辨率组成。同一分辨率下重复确认时只保留最新正在使用的记录；不同分辨率记录并存。F8 开始新识别轮次，但已经持久化并与当前 ROI 尺寸匹配的 scale 可以继续复用。

未配置 scale 时使用分辨率预测窗口；用户拒绝结果后可触发重新搜索并确认新值。
