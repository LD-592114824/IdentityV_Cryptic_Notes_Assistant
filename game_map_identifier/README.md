# Game Map Identifier GUI

本目录包含 Windows GUI、F8 CNN 布局识别、易混淆布局确认、F2/F5 定位调度、scale 管理和路线图虚像渲染。

入口：

```powershell
pip install -r requirements.txt
python run_app.py
```

运行时需要同级 `../game_map_localizer`，以及本目录中的 `assets`、`models` 和 `config`。完整使用方法与算法说明见仓库根目录 [README](../README.md)。
