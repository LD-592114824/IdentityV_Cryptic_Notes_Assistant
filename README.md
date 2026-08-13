# IdentityV Cryptic Notes Assistant

一个面向《第五人格》“加页手记-厄运之女”困难模式地图的本地桌面辅助工具。程序从游戏地图窗口截图，先识别当前随机布局，再把对应路线图通过计算机视觉配准到游戏内地图 ROI，以透明、鼠标穿透的虚像形式显示。

项目只处理屏幕截图，不读取游戏内存、不注入游戏进程，也不会把截图上传到网络。

> 当前仓库对应 V4.3 工程状态。识别模型覆盖 `map_01` 至 `map_22`；路线图与语义定位资产覆盖 `map_01` 至 `map_28` 的一楼/二楼布局。

## 功能

- F8 截图并使用 CNN 识别入口布局。
- 对易混淆布局显示入口图，由用户人工确认。
- F2 / F5 分别定位一楼和二楼，将路线图对齐到游戏地图。
- 每次定位均执行双向几何复核，而不是只在首次定位复核。
- 按地图、楼层和客户端 ROI 分辨率保存及复用 scale。
- 支持路线图透明度、窗口位置、快捷键和同结构布局切换。
- 支持玩家色标检测，并把玩家位置映射到路线图坐标。
- PyInstaller 可构建不依赖用户 Python 环境的 Windows 包。

玩家位置链路使用 `game_map_localizer/player_marker_yolo_runs/.../best_opset12.onnx`。
定位器先在当前地图 ROI 上用 OpenCV DNN 执行 YOLO 推理，识别 `player_1` 至
`player_4` 的色标框并进行 NMS；随后将色标中心由 ROI 坐标按定位得到的
`top_left + scale` 映射到干净模板，再用每张地图的模板到路线图仿射标定映射到
小抄路线图坐标，最后由 GUI 将玩家标记绘制到透明、鼠标穿透的路线虚像上。

## 系统结构

```mermaid
flowchart LR
    A["游戏地图截图"] --> B["固定识别 ROI"]
    B --> C["ResNet-18 / OpenCV DNN"]
    C --> D["地图布局确认"]
    D --> E["一楼或二楼定位 ROI"]
    E --> F["HSV 语义分割"]
    F --> G["多尺度或固定 scale 候选生成"]
    G --> H["双向方向 Chamfer"]
    G --> I["语义一致性与多余结构惩罚"]
    H --> J["候选重排"]
    I --> J
    J --> K["受限仿射微调"]
    K --> L["YOLO 玩家色标检测"]
    L --> M["ROI -> 模板 -> 路线图坐标映射"]
    M --> N["路线图透明虚像"]
```

工程由两个模块组成：

- `game_map_identifier`：Windows GUI、屏幕捕获、CNN 布局识别、交互状态、scale 管理和虚像渲染。
- `game_map_localizer`：语义分割、模板预处理、候选搜索、双向几何复核、玩家检测及坐标映射。

算法细节见 [docs/ALGORITHMS.md](docs/ALGORITHMS.md)，目录和资产职责见 [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)。

## 核心算法概览

### 1. F8 布局识别

程序裁剪固定比例的入口特征区，将图像缩放到 `192 x 128`，使用 OpenCV DNN 加载 ResNet-18 ONNX 模型。模型输出 `map_01` 至 `map_22` 的置信度分布。当前默认运行模式为 CNN-only，历史 ORB/截图样本匹配代码仍保留用于实验和回归。

对于 `map_01 / map_18` 和 `map_04 / map_16 / map_20 / map_21` 等易混淆结构，GUI 会从 `assets/entry_templates` 生成可点击入口图，要求用户明确锁定布局。

### 2. F2/F5 结构定位

定位器对地图 ROI 做 HSV 分割，得到走廊、房间、门、楼梯、结构边缘、可靠可见区、已知背景和未知迷雾等通道。候选阶段使用走廊/房间等语义模板响应，在 scale 范围内生成位置候选；已确认的 scale 会按地图、楼层和 ROI 分辨率复用。

### 3. 全程双向几何复核

每次 F2/F5 的最终结果都会复核，不复用未复核的早期结构结果。复核由两部分组成：

- 方向敏感双向 Chamfer：把结构边缘按法线方向分为 4 个无向角度桶，同时计算观测边缘到模板边缘的正向距离和模板边缘到观测边缘的反向距离。正向约束精确率，反向约束召回率，避免只对齐局部结构。
- 语义一致性与多余结构惩罚：比较走廊/房间标签，并对模板结构覆盖“可靠已知背景”的部分施加惩罚；未知迷雾不作为负样本。

最终分数为阶段一结构分数与几何复核分数的加权组合。配置中默认 `geometric_review_strength = 0.5`。

### 4. 仿射渲染

定位结果先给出 ROI 到干净模板的 scale/translation。随后利用边缘对应点和 RANSAC 估计受约束的 2D 仿射微调；只有当中位边缘误差确实下降、线性尺度变化和锚点位移均在限制内时才接受。GUI 再串联“ROI -> 模板 -> 路线图 -> 屏幕”变换生成透明虚像。

## 快速开始

### 环境

- Windows 10/11
- Python 3.11 或更高版本
- 建议使用虚拟环境

```powershell
git clone https://github.com/LD-592114824/IdentityV_Cryptic_Notes_Assistant.git
cd IdentityV_Cryptic_Notes_Assistant

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r game_map_identifier\requirements.txt
pip install -r game_map_localizer\requirements.txt
```

运行 GUI（建议管理员权限）：

```powershell
cd game_map_identifier
python run_app.py
```

管理员身份运行已打包程序：下载 [Releases](https://github.com/LD-592114824/IdentityV_Cryptic_Notes_Assistant/releases)
中的用户包，解压后右键 `以管理员身份启动工具.bat`。也可以右键
`GameMapIdentifier.exe`，选择“以管理员身份运行”。管理员权限主要用于稳定获取
游戏窗口截图和创建置顶、鼠标穿透的虚像窗口。

当前配置使用相对路径，可从克隆后的仓库直接解析 `assets`、`models` 和同级定位器。首次定位时可能需要按实际游戏窗口设置地图 ROI，并确认当前分辨率对应的 scale。

## 默认快捷键

| 快捷键 | 功能 |
|---|---|
| `F8` | 开始地图布局识别 |
| `F4` | 确认当前入口结构 |
| `F1` | 切换同结构路线布局 |
| `F2` | 一楼定位 |
| `F5` | 二楼定位 |
| `F3` | 返回变体布局 |

快捷键可在 GUI 中修改。游戏地图开关键也可配置为鼠标键或键盘键。

## 测试

主程序核心测试：

```powershell
cd game_map_identifier
python -m pytest tests\test_route_overlay.py -q
```

定位器测试：

```powershell
cd game_map_localizer
python -m pytest tests -q
```

CNN 训练标签测试会导入 PyTorch 训练脚本；只运行应用不需要安装 PyTorch。

## 构建 Windows 用户包

普通用户无需安装 Python：直接下载 Releases 中的
`IdentityV_Cryptic_Notes_Assistant_V4.3_Windows_x64.zip`，解压后运行管理员启动脚本即可。仓库
同时保留完整 Python 源码、测试、配置和 PyInstaller spec，开发者可以按下面步骤
修改算法并重新构建。

二次开发时请从 `main` 分支克隆源码，不要以 Release 中的冻结 EXE 作为开发环境。
仓库包含定位、识别、玩家检测、坐标映射、GUI、配置工具和测试代码；ONNX 是运行
模型，训练脚本位于各模块 `tools` 目录。允许学习、修改和非商业再分发，但须保留
原作者及项目来源说明，不得将原程序或轻微修改版本二次贩卖。游戏图片等第三方素材
仍受其各自权利约束。完整条款见 [LICENSE](LICENSE)。该授权包含非商业限制，因此
属于源码开放授权，不是 OSI 定义的开源许可证。

主程序和定位器分别构建：

```powershell
cd game_map_localizer
python -m PyInstaller --noconfirm GameMapLocalizer.spec

cd ..\game_map_identifier
python -m PyInstaller --noconfirm GameMapIdentifier.spec
```

构建后需要把主程序 `dist/GameMapIdentifier`、定位器 EXE、`assets`、`models`、`config` 和 `templates_processed` 组织到同一个发布目录。仓库不提交 PyInstaller 二进制产物和运行日志。

## 数据与隐私

- `assets/debug`、`samples` 和 `outputs` 默认被 Git 忽略。
- 用户确认的分辨率 scale、截图样本和点击记录不会提交。
- ONNX 模型和地图图像属于运行资产；公开再分发前请自行确认相应素材授权。
- 本项目不是网易或《第五人格》的官方项目。

## 当前限制

- 屏幕缩放、窗口比例或地图 UI 改版后，需要重新标定 ROI/scale。
- 迷雾过多、结构暴露不足时，正反向几何证据都会变弱。
- CNN 当前只有 22 个分类标签；23-28 的定位资产已存在，但需要上游布局选择或未来模型扩展才能自动分类。
- 全程双向复核提高稳健性，也会比未复核的固定尺度快速路径增加响应时间。
