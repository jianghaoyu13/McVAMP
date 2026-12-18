# AZ rev3 右手抓取预览

在仓库根目录使用 [安踏演示环境](../README.md)。首次使用时安装静态碰撞检查依赖，再启动 [Viser 抓取预览](http://127.0.0.1:8086/)。

```bash
conda activate mcvamp
python -m pip install --no-deps --target build/anta_scene/grasp_deps python-fcl==0.7.0.11
python demo/anta_scene/grasp/grasp_preview.py
```

如果环境已安装兼容的 python-fcl，可跳过安装。可通过 `--port` 调整端口，或用 `--file` 加载另一份同格式的抓取拟合数据。预览使用上级目录的场景网格和机器人加载模块，无需启动货架服务或计算点云。

| 文件 | 用途 |
|---|---|
| [grasp_preview.py](grasp_preview.py) | 预览入口、手型调节和尺寸切换 |
| [finger_fit.py](finger_fit.py) | 手指运动学、网格间隙与手型读写 |
| [shoe_box_grasp.json](shoe_box_grasp.json) | 默认读取的原始右手抓取拟合数据 |
| [right_grasp_pose.json](right_grasp_pose.json) | 用户保存的角度和位姿，点击「读取」恢复 |

## 检查手型

启动时显示「原位弯指」。使用「读取」查看上次保存的手型，手动调整后再点击「保存」。切换预设不会自动覆盖文件。

- 「伸直」和「原位弯指」保留输入的右腕与鞋盒相对位姿。默认「原位弯指」中指抵在外侧。手型由 AZ rev3 安装变换和 Psi_R1.local.urdf 指节轴、限位、联动关系生成。六个滑块调整拇指对掌、拇指弯曲和四指弯曲。角度是仿真假设。
- 「入孔对照」将手沿扣孔坐标系平移 (0, 19, −2.5) mm，旋转不变。四种鞋盒分别采用预先搜索的角度。用「孔位」视角、调低不透明度或隐藏其余手指查看蓝色中指。入盒量按中指末节位于内腔的顶点距孔端面的最大深度估计，内腔按外包盒各面内缩 6 mm 近似。
- 逐指显示到鞋盒三角网格的最小距离。绿点表示 0–0.2 mm 贴近，负向穿透只报告相交，不估计穿透量。检查手指与盒、掌与盒、不同手指之间以及非根指节与掌的相交。未做插入路径、受力稳定性、材料变形或整机检查。
- 「保存」覆盖本目录的 `right_grasp_pose.json`，包含角度、位移、盒型与修正后的 EE 相对位姿。「读取」在当前源文件上重放角度和位移。原始 JSON 与 URDF 不变。
