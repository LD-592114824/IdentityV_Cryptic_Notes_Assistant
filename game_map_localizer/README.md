# Game Map Localizer

本目录是路线虚像的语义 CV 定位器。它接收地图 ROI 和已确认的 `map_xx_1st/2nd`，输出模板位置、scale、候选评分、玩家坐标以及可选的 ROI 到模板仿射矩阵。

核心流程为 HSV 语义分割、候选生成、双向方向 Chamfer、语义一致性/多余结构惩罚、候选重排和受限仿射微调。完整说明见仓库根目录的 [算法文档](../docs/ALGORITHMS.md)。

```powershell
pip install -r requirements.txt
python preprocess_templates.py --config config.yaml
python localize_frame.py --config config.yaml --image path\to\roi.png --map-id map_09_1st
```

主程序正常运行时会生成每次调用的运行时 JSON 配置，并可通过 `GameMapLocalizer.exe --worker` 使用常驻进程协议。
