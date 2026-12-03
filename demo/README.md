# Demos

- [Dual TCP planning](dual_tcp_planning/README.md): drag PSI R1's two TCP targets,
  select a VAMP planner, solve, and inspect the resulting motion and TCP curves.
- [轨迹回放与重规划对比](diaplay_trajctory/README.md)：在 Viser 中播放 YAML 轨迹，
  按顺序组合片段，检查关节运动、接缝跳变和左右 TCP 路径；支持单条端点重规划、连续曲线计时、批量报告和逐对碰撞诊断。默认端口 8081。

```bash
conda activate mcvamp
python demo/dual_tcp_planning/run.py
```

```bash
conda activate mcvamp
python demo/diaplay_trajctory/run.py
```
