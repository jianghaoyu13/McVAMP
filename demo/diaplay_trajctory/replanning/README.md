# 单条轨迹重规划与节拍对比

在主 demo 的“重规划对比”页选择轨迹、终点约束和规划器，再点击 **“仅球模型快速规划（所选轨迹）”**。该入口只使用当前 39 球模型，起点、终点和整条路径均跳过 visual OBJ 精细复核，不启动 Coal 进程。关节限位、锁定关节、起终条件、平滑后的球碰撞、速度/加速度/jerk 检查仍保留；成功结果可直接选为“新轨迹”并排播放。快速模式不保证一定规划成功。

需要精细验证时使用“规划并完整复核（所选轨迹）”或“批量规划并完整复核（全部轨迹）”。两种入口共用上方设置、取消与播放操作。任务在独立进程执行；取消或修改请求后，旧任务不会替换新结果。报告可通过“已有报告目录”重新载入。

## 模型与环境

普通回放无需编译。重规划使用独立的 `psi_r1_trajectory18`：腰部 4 轴与双臂 14 轴，头部固定为录制常值；手指零位。原有机器人变体保持可用。

```bash
conda activate mcvamp
python -m pip install -r demo/diaplay_trajctory/requirements.txt
# 使用仓库已有 Cricket/Coal 环境。首次搭建方法见 robot_artifacts/README.md。
python robot_description/psi_r1/prepare_visual_collision.py
python robot_description/psi_r1/refine_waist_spheres.py
python robot_description/psi_r1/prepare_18dof.py
python demo/diaplay_trajctory/replanning/prepare.py
python robot_artifacts/manage.py generate psi_r1/waist_18dof psi_r1/trajectory_18dof
python robot_artifacts/manage.py build --jobs 2
# 将上一步输出的 packages/<时间>/*.whl 安装到当前环境：
python -m pip install --no-deps --force-reinstall <刚生成的wheel路径>
python demo/diaplay_trajctory/run.py
```

完整复核的 Mesh 审计默认调用 `build/cricket-env/bin/python` 中的 Coal。仅球模型快速规划不依赖该运行环境。它在独立进程中导入原生库，不与 VAMP 混用。如果没有该环境，也可以单独创建：

```bash
python -m venv build/replanning-mesh-env
build/replanning-mesh-env/bin/python -m pip install coal==3.0.1 scipy
python demo/diaplay_trajctory/run.py --mesh-python build/replanning-mesh-env/bin/python
```

局部球调整使用 mcvamp 中的 NumPy/SciPy/trimesh 和两个 link 的外观三角网格；不使用 collision 箱体拟合。原始 35 球及两个 14 自由度变体保持不变。Cricket 编译环境与 Coal 诊断环境遵循仓库 artifact 文档。更改限值、URDF、SRDF 或球覆盖后需要重新 prepare/generate/build/install。启动实验会检查输入哈希、实际原生关节范围、球数量与球 FK，避免误用旧 wheel。模型哈希包含局部调整来源与报告，旧模型结果不能直接当作当前验收。

## 两种实验与完整状态

- **Pose 固定**：从原始首帧出发，左右 TCP 的终点位置和朝向固定；多初值原生 IK 包含原始末帧，最多保留 8 个不同有效关节解。每个候选都规划、简化、平滑、计时并复核，按最终运动用时排序。不同末关节解只报告单段收益。
- **Pose＋关节角固定**：直接使用原始末关节角，无终点 IK。TCP 通过完整 URDF FK 独立验收。该模式才可能用于组合时间估算。

两种模式允许改变中间路径，不保证搬箱、推箱、持物朝向或障碍约束等业务效果等价。位置容差 3 mm，朝向容差 2°，固定关节终点误差不超过 `1e-5 rad`。起点不投影、不移动。

20 轴录制允许腰部和双臂共 18 轴运动，头部保持记录值；4 轴文件只允许腰部运动，其他关节由 `shoe_home` **末帧**补齐。也可先载入业务组合、将主播放时间移至同名片段，再点击“采用当前业务片段首帧”。展开“完整起始状态与活动关节”可以检查全部 32 个独立关节。原生 `pin_sampler` 同时用于规划、简化和 IK，固定未授权的关节。

默认每种模式、每个规划器进行 3 次试验；IK 种子为 42，Halton 偏移为 0、4096、8192。默认预算 5000。RRT-Connect 和 AORRTC 分别汇总成功率、最优与中位运动时间，计算耗时另列。

## 短路径与终点姿态

默认“短路径优先”，代价为 `J = Lw + λ Dgoal`：`Lw` 是最终连续曲线的加权关节弧长，`Dgoal` 是新终点相对录制末帧的加权关节距离，默认 `λ=0.5`。腰部四轴转角乘 2 后与双臂一起计算欧氏距离；使用实际有界关节差，不把 ±2π 当作等价角。固定关节终点模式的 `Dgoal` 为零。

“终点姿态保持权重”控制软代价；“限制终点单关节偏差”是独立硬约束，默认每轴不超过 60°。Pose IK 使用 160 个确定性初值，先从录制末帧及附近扰动搜索，再在允许范围内采样。每个投影结果重新检查 Pose、偏差、限位与碰撞；全部搜索结束后按起终直线长度加终点代价排序，最多保留 8 个候选。不因局部无解自动扩大偏差范围。关闭偏差限制才允许全范围候选。

轨迹专用模块通过轻量 `templates/weighted_fk.hh` 复用原始运动学模板，并提供原生 `Robot::cost`。AORRTC 的路径优化和原生简化均使用上述加权边代价；RRT-Connect 负责寻找可行路径，随后按相同代价简化。终点姿态项对一个固定终点是常数，用于终点候选及最终结果筛选。其他三个机器人变体不改动。启动时用原生 `Path.cost()` 探针拒绝没有更新代价的旧 wheel。

几何路径简化后，仍按五次连续样条平滑、计时并复核。最终曲线重新积分弧长；各关节累计转角按区间导数零点计算，运动范围按解析极值计算。报告保留积分误差估计、普通/加权长度、逐关节累计转角、运动范围、相对原末帧的偏差及总运动时间。“所选新轨迹的关节运动量”可查看角度表。

短路径优先按 `(J, 用时)` 选择导出的轨迹；时间优先按 `(用时, J)` 选择。报告中的最优/中位用时独立统计成功试验的最快用时，`selected_duration_s` 才是实际导出曲线的用时；组合估算也使用导出曲线的用时。较短路径不保证更快，Pose 结果仍不能直接替换下一业务片段。

本次 `shoe_home` 验证中，60° 和 120° 的 160 初值搜索均未找到有效终点，这不证明范围内不存在解。明确设为 180°、权重 0.5 后，两个规划器均得到 0.675 s 的球模型有效结果：关节路径长度 1.559 rad，最大单关节运动范围 44.3°，相对原末帧最大偏差 147.9°。权重改为 5 时选择 1.586 s、终点最大偏差 88.7° 的结果。原录制路径仍被球模型拒绝，因此不据此提供有效基准加速比；精细 mesh 复核也没有被这组球模型实验替代。

## 限值与连续计时

限值源是 `../config/psi_r1.yaml`。控制器数组顺序为头 yaw/pitch、躯干 yaw/pitch、膝、踝、左臂 1–7、右臂 1–7，**不使用轨迹列顺序**。位置范围取该文件与 URDF 的交集，速度取 stream、机器人配置与 URDF 的最小值，加速度和 jerk 来自 stream。不会导入 IK 屏蔽、前馈倍率或业务策略。

原曲线在原时间节点上用位置、速度、加速度重建分段五次 Hermite 曲线；缺少导数字段的文件仅支持普通回放，实验会明确拒绝。原节点及其导数被保留。新路径去除连续重复点，以关节空间弧长构造五次样条，首末速度与加速度为零。

每个多项式区间对位置及一至三阶导数求导数零点，检查节点之间的极值；按所有关节最严格的速度、加速度、jerk 比例统一缩放时间，总时长向上取整至 1 ms。这里得到满足所选约束的可行计时，不是全局时间最优。Hermite 重建可能暴露录制位置与导数不一致造成的较大区间 jerk，重新计时也可能比原录制更慢。

报告区分原录制时间、原曲线重新计时、新规划路径计时。原始空间路径无效时，重新计时值只用于诊断，不能通过放慢消除位置越界或碰撞；不提供相应有效基准加速比。原录制若动态超限，也不会作为有效原录制加速比基准。

## 严格碰撞审计与当前数据结论

精细参考使用 `robot_description/psi_r1/urdf/Psi_R1.visual_collision.urdf`：由 `prepare_visual_collision.py` 从本地模型生成，每个 link 的 collision 完整复制其 visual 的原始几何、origin/rpy 与 mesh scale。67 个 link、66 个 joint、56 份 visual mesh 被保留；无 visual 的 link 不添加碰撞几何。原始 local URDF 和 39 球规划模型均不改动，旧 collision 盒体不参与本 demo 的验收。

SRDF 仍为 `robot_description/psi_r1/urdf/Psi_R1.waist18.srdf`，没有新增全局忽略对。固定组件与本次锁定关节的有限路径继承规则保持不变。原生球模型负责规划；完整模式对起终点及整条候选曲线使用 visual 网格精细复核，快速模式跳过该步骤。报告记录各自实际执行的检查。

56 份原始 visual mesh 使用 Coal 三角 BVH 检查，共 795,211 个三角面；不做盒体、凸包或球替代。AABB 仅用于排除不可能接触的 pair。相交判定在 pair 的局部相对坐标系执行，并按连接路径上实际关节值精确缓存；不取整角度、不改变碰撞阈值。模型哈希包含新参考 URDF、56 份 visual 文件、生成脚本、检查程序及 FK，旧盒模型报告会被标记为历史结果。

这里检查的是三角表面相交：分离时报告表面距离，相交时距离为 0 并显示接触位置，不把 BVH 结果当作实体穿透深度。开口网格的完全包含、实机几何一致性和精确连续碰撞证明不包含在本次切换中。

两个 18 自由度变体使用共享的 39 球紧凑模型：以真实外观三角网格将 `body_link2` 末端球拟合为 4 个、`body_link4` 底部球拟合为 2 个，其余 32 球保留。上一版 69 球减至 39 球，腰部局部球仍为 6 个，另调整 1 个上部球，原有及 69 球已认证的三角面覆盖均不丢失，仍保留 2 mm 局部余量。细节见 `robot_description/psi_r1/waist_sphere_refinement.json`；外观 mesh 不闭合，不能宣称完整实体或实机碰撞校准完成。`geometry_baseline.json` 记录来源与限值；`waist18_baseline_audit.json` 比较原生 FK、329 个姿态及恢复的 11 对检查；`waist_sphere_compaction_audit.json` 对照肩部校准前后 39 球的全部录制曲线检查点。参考 collision mesh 的粗包络交叠不自动等同于机械干涉。

**visual 切换后按新几何重新验收。** `shoe_home` 首帧球检查通过；实际 visual 表面仍检出底座、臂根、腕部及手指装配面的相交，保留其待审查状态，不通过隐藏 pair 或移动起点制造成功。此前“7 对/17 对盒体接触”等统计只属于旧几何基准。`body_link4/right_arm_link2` 当前球间隙为 +4.714 mm，visual 表面间隙为 +15.118 mm。`shoe_upper_1～4` 的新位置限值越界仍独立报告。

整条曲线检查包括所有多项式节点和中点，再按间隔不大于 5 ms、单关节行程不大于 0.01 rad 加密；原生球模型另检查相邻状态之间的运动。**Mesh 使用有限分辨率复核，不是精确的连续碰撞证书。** 位置与动态极值则在每个连续多项式区间求取。

## 无界面运行与报告

```bash
# 全部 36 条审计，不运行规划
python demo/diaplay_trajctory/run.py --audit
# 默认两种终点模式、两个规划器、各三次；逐条失败不终止批处理
python demo/diaplay_trajctory/run.py --benchmark
# 仅球模型快速规划；无需 Coal，仍执行球检查与动态约束检查
python demo/diaplay_trajctory/run.py --benchmark --collision-mode sphere-only \
  --trajectory shoe_home.yaml --goal-mode fixed --planners rrtc --repeats 1
# 短路径优先，默认终点每轴限制 60°，姿态代价权重 0.5
python demo/diaplay_trajctory/run.py --benchmark --collision-mode sphere-only \
  --trajectory shoe_home.yaml --goal-mode pose --objective short \
  --goal-weight .5 --max-goal-deviation-deg 60
# 改为时间优先；偏差设为 0 时明确关闭硬限制
python demo/diaplay_trajctory/run.py --benchmark --collision-mode sphere-only \
  --trajectory shoe_home.yaml --goal-mode pose --objective time --max-goal-deviation-deg 0
python demo/diaplay_trajctory/run.py --benchmark \
  --trajectory shoe_home.yaml --trajectory shoe_upper_1.yaml \
  --goal-mode fixed --planners rrtc aorrtc --repeats 3 --budget 5000
# 指定新输出目录（必须尚不存在，防止覆盖旧报告）
python demo/diaplay_trajctory/run.py --benchmark --output experiments/debug/my_comparison
python demo/diaplay_trajctory/run.py --comparison-self-test
python robot_description/psi_r1/audit_18dof.py
```

`--reference <JSON>` 可以读取包含 `full_start` 数组的既有 case 报告，传入完整起始参考；文件中明确记录的关节仍采用其首帧。自定义轨迹目录沿用 `--trajectory-dir`。SIGTERM、Ctrl+C 或界面取消会中止批处理并保留已完成结果。

默认写入 `experiments/debug/replanning/<时间与唯一编号>/`：

- `report.json`：所有 case、模型和限值来源；`report.csv`：可筛选的模式/规划器汇总。
- `<原文件名>.json`：该文件的完整审计、预检查、候选试验、失败原因与统计。
- 通过复核的候选最优路径才会生成 `<原文件名>_<模式>_<规划器>.yaml`，1 ms 输出 q/v/a，带原始数据、模型、限值、完整起始状态和活动范围的溯源信息。
- 同名 `.npz` 保存连续多项式供对比播放，`allow_pickle=False` 读取。`progress.json` 提供当前进度。原 YAML 始终不覆盖。

JSON、CSV、导出 YAML 及 Viser 结果均区分 `collision_mode=full/sphere-only`。快速报告将 `mesh_check_status` 标为 `skipped`、mesh 碰撞数量留空，不能解释为“mesh 零碰撞”。基准有效性和加速比仅针对本次所选的模型范围；快速结果明确显示“仅球模型验证，未进行精细复核”。快速结果不混入现有完整复核的组合时间估算。

“显示并排对比”使用同一个真实时间轴，先结束的一侧保持终点；左右 TCP 用蓝、橙路径表示，机器人仅在显示位置上错开。左侧可选录制时间或重新计时的原曲线。没有有效新轨迹时只显示原曲线并标明拒绝结果，不伪造右侧结果。

“估算当前组合”只采用固定关节终点结果，逐段严格匹配完整起始状态、活动关节、源数据和当前模型/限值哈希。重复片段独立累计，Pose 模式不能直接替换下一段。未匹配段保留原录制时间并显示替换数量；接缝跳变不补过渡时间。所有累计均标为**已录制上身动作时间估算**，不包括底盘导航、抓放、等待和在线并行时序，也不自动认定全组合有效。

## 上下文碰撞规则与逐对诊断

“碰撞诊断”页支持按 link 对查看外观、当前局部调整球、原始 35 球对照、参考 collision mesh、最近点/接触位置，扫描整条原曲线并跳到首次重叠，以及手动调节腰部。原始球切换仅用于显示，扫描与规划始终使用当前模型。手动观察和参考样本不会改动原文件或重规划起点。详细操作见 demo 主说明。

Mesh 审计现按每条轨迹的实际活动关节、锁定值建立独立上下文。原 SRDF 文件不变。规则继承严格限定为：一个原 SRDF 已排除的装配 pair，如果其连接路径的关节在本次实验中全部锁定，则该**单条已批准路径**上的中间 link 及其 URDF 固定组件继承装配关系。不会把不同已批准路径拼接成全局豁免；不会仅因两个 link 锁定或相邻而排除它们。

例如，录制头部固定时，`body_link4/head_link1` 可以追溯到原 SRDF 的 `body_link4/head_link2`，并明确列出所依据的 `head_yaw_joint/head_pitch_joint` 锁定值。原始参考 mesh 的重叠仍能在诊断页查看；只是该上下文下不再重复作为独立碰撞阻断。若检查状态改变了锁定关节，worker 会拒绝请求，必须先重建上下文。

`body_link2/body_link4` 跨两个活动关节，继续检测。未经规则覆盖的接触分别标为“锁定部件接触待确认”“活动关节连接接触待确认”“非相邻活动部件待校准”，保留现有 mesh 验收门槛；这些状态不自动等同于实机干涉。

完整报告包含 `mesh_policy_context`、派生排除关系与证据、逐 pair 分类及模型未校准状态。当前 `shoe_home` 首帧球检查通过，visual 表面仍有 10 对装配接触，因此完整模式仍拒绝起点；快速模式不会由这些 mesh 接触阻断。其原始末帧仍被球模型拒绝，固定关节终点模式会报告终点拒绝；跳过 mesh 不会跳过球检查。局部调整不宣称整机碰撞校准、录制轨迹规划或节拍优化已经成功。载入旧模型报告时仅复用输入状态，不沿用过期的首次重叠时间，须重新扫描。
