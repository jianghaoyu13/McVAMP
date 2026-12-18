# Demos

- [安踏现场预览](anta_scene/README.md)：在 Viser 中对比 PSI R1 AZ rev3 固定腰部和腰臂协同的掌心可达点云，按料筐层筛选并点击恢复姿态，选择上层目标进行单手规划和回放。默认端口 8085。
- [安踏右手抓取预览](anta_scene/grasp/README.md) 在 Viser 中切换鞋盒尺寸、调节手指、检查网格间隙并保存手型。默认端口 8086。
- [开口纸箱上沿刚性抓持](carton_rigid_drag/README.md)：恢复 `carton_upper_pick.yaml` 末帧，双掌固定在箱子同一上沿，拖动箱子协同平移和旋转。固定忽略碰撞，仅仿真；默认端口 8084，保留 8083 原效果。
- [双臂刚性夹持拖动](bimanual_rigid_drag/README.md)：拖动双掌心 TCP 中点的六自由度操纵器，双臂协同平移和旋转虚拟夹持物，支持掌心偏移校准，全程检查掌心相对位姿、关节限位和碰撞。默认端口 8083。
- [TCP 曲线跟踪与受约束避障](tcp_curve_tracking/README.md)：PSI R1 腰部＋双臂 18 轴，支持七类手工曲线（含多点折线）、34 条完整录制轨迹的初始姿态恢复与双 TCP 跟踪、原始回放对照、手臂避障、暂停调姿和批量报告。默认端口 8082。
- [Dual TCP planning](dual_tcp_planning/README.md): drag PSI R1's two TCP targets,
  select a VAMP planner, solve, and inspect the resulting motion and TCP curves.
- [轨迹回放与重规划对比](diaplay_trajctory/README.md)：在 Viser 中播放 YAML 轨迹，
  按顺序组合片段，检查关节运动、接缝跳变和左右 TCP 路径；支持单条端点重规划、连续曲线计时、批量报告和逐对碰撞诊断。默认端口 8081。

```bash
conda activate mcvamp
python demo/carton_rigid_drag/run.py
```

```bash
conda activate mcvamp
python demo/bimanual_rigid_drag/run.py
```

```bash
conda activate mcvamp
python demo/tcp_curve_tracking/run.py
```

```bash
conda activate mcvamp
python demo/dual_tcp_planning/run.py
```

```bash
conda activate mcvamp
python demo/diaplay_trajctory/run.py
```
