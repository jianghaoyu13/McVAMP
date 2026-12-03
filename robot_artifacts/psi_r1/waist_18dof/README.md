# PSI R1 腰臂 18 自由度：39 球紧凑模型

本变体使用 `robot_description/psi_r1/urdf/Psi_R1.waist18.spherized.urdf`，保留原 14 自由度模型的 32 个球，局部重拟合 `body_link2` 末端球与 `body_link4` 底部球。`body_link2` 使用 4 个局部球，`body_link4` 下部使用 2 个，上部另校准 1 个，总计 **39 球**；上一版为 69 球，数量减少约 43.5%，腰部局部球仍为 6 个，另调整 1 个上部球。原始 35 球和两个 14 自由度变体不改动，SRDF 仍为原来的 25 对忽略，腰部解锁恢复的 11 对继续检测。

`refine_waist_spheres.py` 读取原始球和两个 link 的真实外观三角网格。长边细分至 15 mm 后，以固定球数对局部三角面进行面积加权聚类，使用凸约束优化包围球。移除上一版 80 mm 半径上限，直接优化球心与半径；躯干底部额外最小化沿外侧方向的支撑范围，避免球向腰部空隙外扩。最终半径按全部三角面顶点重新计算，并保留 **2 mm 表面余量**。拟合目标不读取轨迹，不采用 collision 箱体拟合；球数候选另经腰部、录制端点和全曲线回归筛选。

每个相关三角面必须由一个保留球或替换球覆盖全部三个顶点；球的凸性保证整个三角面被覆盖。`waist_sphere_refinement.json` 保存输入哈希、紧凑参数和覆盖证明，并检查原始模型及上一版 69 球已经认证的三角面都没有丢失。上一版球定义仅作为回归参考保存在 `calibration/waist_dense69.json`，不编入运行模型。外观 mesh 不闭合，表面覆盖证明不能代替实体内部覆盖或实机安全认证。

`shoe_home` 首帧 `body_link2/body_link4` 的球间隙为 **+19.236 mm**，原始 35 球为 −41.846 mm，上一版 69 球为 +4.607 mm。这不表示其他 pair 或整条轨迹通过。`audit_18dof.py` 复核 257 个腰部姿态、72 个录制端点和 32 个跨变体相同姿态；`audit_sphere_compaction.py` 在全部录制曲线检查点对照本次和肩部校准前的 39 球，并核对参考 mesh 检出情况。结果分别记录在 `waist18_baseline_audit.json`、`waist_sphere_compaction_audit.json`。

```bash
conda activate mcvamp
python robot_description/psi_r1/refine_waist_spheres.py
python robot_description/psi_r1/prepare_18dof.py
python demo/diaplay_trajctory/replanning/prepare.py
python robot_artifacts/manage.py generate psi_r1/waist_18dof psi_r1/trajectory_18dof
python robot_artifacts/manage.py build --jobs 2
python -m pip install --no-deps --force-reinstall <wheel路径>
python robot_description/psi_r1/audit_18dof.py
python demo/diaplay_trajctory/run.py --benchmark --output <新报告目录>
python robot_description/psi_r1/audit_sphere_compaction.py --report <新报告目录>/report.json
```
