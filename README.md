# 第五人格摸金助手

Windows 桌面助手，从游戏地图截图识别当前布局，将路线叠加到游戏画面，并在小抄中显示楼层与玩家位置。此仓库包含 **2.3.0** 对应的主程序、定位器、Qt 界面、路线工坊、测试和用户包构建脚本。

- [官网、完整安装包及升级说明](https://feixialedi.com/#release)
- [固定版本 2.3.0 下载](https://github.com/LD-592114824/identityv-map-assistant/releases/tag/v2.3.0)

## 游戏模式

| 模式 | 地图识别与路线 |
|---|---|
| 厄运之女 · 困难 / 噩梦 | CNN 识别入口布局，OpenCV 定位当前楼层，小抄与透明虚像显示所选路线。 |
| 磷光症 · 困难 / 噩梦 | 按 G 联合识图和定位。未锁定时由入口 NCC 锚点限定各候选的局部搜索范围，相同入口保留候选供玩家确认。锁定后可按 G 对齐虚像。 |

磷光症现有困难 24 张、噩梦 20 张干净底图。11 月 26 日新增的困难 16–25 号、噩梦 16–20 号使用 Scale 1.2665，之前的地图使用 1.490。展十路线覆盖全部新增地图，凉哈皮覆盖其中 14 张；噩梦 18 号选择凉哈皮时显示干净底图。路线工坊支持导入原图、自动配对、按楼层补充、绘制路线与文字。

## 从源码启动

建议 Windows x64、Python 3.12。新版路线图、ONNX 模型和预计算模板可从正式安装目录恢复，资源清单按文件记录 SHA256。先安装上面的 **2.3.0 完整版**，或使用已由官方补丁升级至 2.3.0 的安装目录。然后在仓库根目录运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r game_map_identifier/requirements.txt -r game_map_localizer/requirements.txt
.\.venv\Scripts\python.exe game_map_identifier/tools/restore_release_assets.py
.\.venv\Scripts\python.exe game_map_identifier/run_app.py
```

自选安装位置时，在资源恢复命令末尾加上 `--from-install "实际安装目录"`，该目录中应能看到 `GameMapIdentifier.exe` 和 `release.json`。恢复工具只复制清单中的资源，支持中断后重新运行。个人路线、截图和校准记录保存在各自工作区。实际热键以程序「操作与热键」设置为准。

## 工程目录

- `game_map_identifier/src` 包含识别流程、小抄、路线渲染、路线工坊、设置和 Qt 界面。
- `game_map_localizer/src` 包含语义分割、模板预处理、CV 匹配与玩家色标检测。
- `game_map_identifier/packaging` 包含用户包资源清单与构建说明。发布者自行提供签名私钥。
- `game_map_identifier/tools` 包含路线重建、校验、完整安装包和差异补丁构建工具。
- `docs` 保留早期版本的算法和工程说明。

## 验证

完成资源恢复后，可从主程序目录运行回归测试：

```powershell
cd game_map_identifier
..\.venv\Scripts\python.exe -m pytest tests/test_phosphorosis_templates.py tests/test_phosphorosis_route_affines.py tests/test_phosphorosis_route_display.py tests/test_software_distribution.py -q
```

公开源码沿用仓库原有的[非商业许可](LICENSE)。游戏图片、作者路线图及第三方组件的权利分别归其权利人所有。
