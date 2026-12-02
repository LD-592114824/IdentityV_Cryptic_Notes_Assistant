# Mac 标注工具交接包

双击 `run_mac.command` 即可启动。首次运行会：

1. 查找 `python3`；若系统有 Homebrew 且没有 Python，则尝试安装 Python。
2. 创建 `.venv`。
3. 安装 OpenCV、NumPy、Pillow、PyYAML；`scikit-image/scipy` 为可选增强依赖。
4. 启动 V7 稀疏 Scribble 标注器。

数据已随包放在 `samples_precropped/`，共 3585 个主程序预裁切 ROI，每个样本只包含 `roi.png` 与 `meta.json`。标注结果写入 `dataset/`。

若 macOS 阻止脚本执行，在“终端”中运行：

```bash
cd <解压目录>
chmod +x annotation_tool/run_mac.command annotation_tool/setup_and_run_mac.sh
./annotation_tool/run_mac.command
```

快捷键和标注流程见 `annotation_tool/README.md`。
