# 磷光症实际观察

用户2026-11-05提供的2560×1440截图，裁出屏幕ROI `(830,41,1474,1332)`，未改变像素。
`provenance.json` 保存完整原截图SHA-256；文件中无玩家名区域。

- nightmare12_b1/b2：用户人工确认噩梦12，独立墙线测得统一ROI→模板Scale1.490。
- entrance_unknown_b1：近乎纯迷雾，仅知道楼层-1，不赋予地图编号，应拒绝对齐/确认。

缩小回放只检验分辨率适配，不作为额外独立游戏样本。测试使用真实G流程的game_view分支，不以模板合成图代替雾区回归。

- wide_entry_b1：用户指定的20261105_230910_124140_nightmare_43ce9b/input_roi.png，入口宽灰区曾被误删。原ROI SHA256为342dc84a371e6aea4c6ba26381cb28564c3ef32f74eba6e2df2786a2ff06fcf2；真实地图编号未人工确认。配套legacy_corridor/legacy_masked来自同一目录当时程序保存产物，用于验证用户确认后原低耗时分支逐像素不变；测试中指定locked_map不构成该样本地图身份真值。
