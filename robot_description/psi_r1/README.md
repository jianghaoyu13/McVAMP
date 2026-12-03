# PSI R1 Robot Description

## 在 McVAMP 中使用本地资源

从 McVAMP 仓库根目录访问：

```text
robot_description/psi_r1/urdf/Psi_R1.local.urdf
robot_description/psi_r1/meshes/
```

`Psi_R1.local.urdf` 基于 `Psi_R1.urdf`，只将 88 处
`package://psi_r1/meshes/` 替换为 `../meshes/`。相对路径以 URDF
所在目录为基准，无需安装 ROS 包或访问 COS；关节、惯量、几何和 mesh
缩放参数保持原样。请将 `urdf/` 和 `meshes/` 一起移动。

使用当前 Python 示例相同的加载器检查模型（在仓库根目录运行）：

```python
from pathlib import Path
import yourdfpy

urdf_path = Path("robot_description/psi_r1/urdf/Psi_R1.local.urdf").resolve()
robot = yourdfpy.URDF.load(str(urdf_path))
print(robot.actuated_joint_names)
```

现有示例的 `VAMP_ROOT` 用于查找 `vamp/` 自带资源，不需要为这个目录修改它。
后续 PSI R1 示例应直接使用上面的模型路径。

### 模型版本

双手安装方向已统一修正：`joint_hand1_link_base`、`joint_hand2_link_base`
使用 `rpy="0 0 0"`，相对先前版本绕局部 Z 轴翻转约 180°，安装 `xyz`
保持原值。标准、本地、COS、XY、rev1 及球化版本使用同一修正；demo 直接
加载模型，不再叠加手部旋转。现有 `left_arm_ee_link`、`right_arm_ee_link`
位于安装关节上游，TCP 定义、轨迹关节角和自由度保持不变。手掌碰撞球则
随安装方向变化，相关生成代码和运行环境中的 wheel 需要同步更新。

- `Psi_R1.urdf`：保留原始 ROS `package://psi_r1/` 引用。
- `Psi_R1.local.urdf`：本项目本地加载入口，与标准版本仅资源路径不同。
- `Psi_R1.visual_collision.urdf`：独立的精细碰撞参考，逐 link 将原始 visual 几何及位姿、缩放复制到 collision，由 `prepare_visual_collision.py` 自动生成；保留全部关节结构，不修改源文件。轨迹重规划 demo 和诊断页以此替换旧碰撞盒体。
- `Psi_R1_XY.urdf`：固定了 ankle、knee 两个关节，与标准版本自由度不同。
- `Psi_R1_rev1.urdf`：手臂尺寸、部分关节限位和末端偏移不同，不能仅作为路径变体替换。
- `Psi_R1.cos.urdf`：保留远端 HTTPS 资源引用，上传说明见 `psi_r1_cos_urdf.md`。
- `Psi_R1.spherized.urdf`：将同事提供的 `psi_r1_v1.yml` 中 35 个球写入
  标准本地模型，保留 visual、inertial 和全部 joint；仅 21 个 link 有碰撞球。

球化 URDF 的覆盖范围尚未完整验证。下面的接入使用这一实验模型，固定躯干、
头部和手指，保留双臂 14 个规划关节。

所有球模型使用的 SRDF 统一存放在本目录的 `urdf/` 下：

- `Psi_R1.srdf`：原始姿态和全零姿态的双臂 14 自由度变体，36 对忽略规则。
- `Psi_R1.waist18.srdf`：腰臂 18 自由度和录制轨迹专用 18 自由度变体，25 对忽略规则。

`robot_artifacts` 中的 recipe、生成元数据，以及轨迹重规划 demo 的 mesh 审计均引用这里的源文件。

精细参考生成与核验：`python robot_description/psi_r1/prepare_visual_collision.py`。
`visual_collision_reference.json` 记录源/输出 URDF、生成脚本和全部 visual mesh 的哈希。
原生 39 球仍负责快速规划，新 URDF 供 Coal 三角表面复核和 Viser 诊断显示使用，不需要为这次参考切换重编译球模型。

双臂 14 自由度保留原始 35 球。两个 18 自由度变体共享
`urdf/Psi_R1.waist18.spherized.urdf`：以真实外观三角网格为依据，局部重拟合
`body_link2` 末端球和 `body_link4` 底部球为 4＋2 个球，并调整躯干上部 1 个球；其余 32 球保留，总计 39 球，
相比上一版 69 球减少约 43.5%。
`refine_waist_spheres.py` 可复现生成，`waist_sphere_refinement.json` 记录参数、
网格哈希及局部表面覆盖证明；不使用碰撞箱体，也不以录制姿态调参。
`prepare_18dof.py` 仍推导原来的 25 对 SRDF，恢复的 11 对继续检查。
`audit_18dof.py` 复核原生 FK、329 个姿态、原始/调整球对照和外观 mesh。
`audit_sphere_compaction.py` 对照肩部校准前后 39 球的全部录制曲线检查点；
69 球仅作为回归参考保存在 `calibration/waist_dense69.json`，不编入模型。
`shoe_home` 首帧这一对间隙从 −41.846 mm 变为 +19.236 mm，但整机碰撞校准尚未完成。

### 双臂 14 自由度 McVAMP 接入

`planning_defaults.json` 保存按关节名记录的默认值；躯干、头部取 cuRobo YAML
的默认姿态，手指取零位。活动关节为 `left_arm_joint1..7`、
`right_arm_joint1..7`，左右末端为 `left_arm_ee_link`、`right_arm_ee_link`。

`prepare_mcvamp.py` 生成：

- `urdf/Psi_R1.srdf`：将原 151 对忽略关系收紧为 36 对，仅保留固定组件内部
  以及跨一个活动关节的相邻组件之间、且原 YAML 已忽略的关系。
- `../../robot_artifacts/psi_r1/original_14dof/recipe.json`：14 自由度生成配置；全零变体在 `zero_14dof/recipe.json`。
- `planning_defaults.json`、`self_collision_filter.json`：固定姿态和忽略对变更记录。

`self_collision_audit.json` 是对原 YAML 忽略表的 257 个姿态抽样诊断（随机种子
42，第一帧为默认姿态）。其中出现手臂与头部等被原表忽略的重叠，因此恢复了
非相邻组件间的检测。抽样不能证明球覆盖完整或忽略对绝对安全；36 对策略专用于
当前固定躯干、头部、手指的模型，更改活动关节时应重新生成并检查。

从仓库根目录准备并编译 cricket（本次使用 macOS Apple Silicon、系统 Clang）：

```bash
conda env create --prefix ./build/cricket-env --file robot_description/psi_r1/cricket_environment.yml
conda activate ./build/cricket-env
python robot_description/psi_r1/prepare_mcvamp.py
cmake -S cricket -B build/cricket -G Ninja -DCRICKET_BUILD_JIT=OFF -DBUILD_TESTING=OFF \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" -DPKG_CONFIG_EXECUTABLE="$CONDA_PREFIX/bin/pkg-config"
cmake --build build/cricket --target fkcc_gen -j 2
python robot_artifacts/manage.py generate
python robot_artifacts/manage.py verify
```

然后编译 Python 模块；以下保留之前使用的 Panda、双 Panda：

```bash
conda activate mcvamp
python robot_artifacts/manage.py build
# 从命令输出的归档目录中选择 wheel 安装：
python -m pip install --no-deps --force-reinstall <归档目录中的wheel路径>
python -c "import vamp; print(vamp.robots)"
python experiments/python/verify_psi_r1.py
python experiments/python/psi_r1_example.py
python experiments/python/psi_r1_example.py --visualize --show_spheres
```

基础 demo 在空环境中做双臂 RRT-Connect，无任务空间约束，进行自碰撞、关节限位、
路径检测，默认输出 `experiments/debug/psi_r1.csv`。可视化按关节名把 14 维路径
映射回完整模型，并保持其他关节固定，支持滑条、播放和碰撞球叠加。
可通过 `--output=...` 改轨迹路径；`--problem=...` 可读取包含 `start`、`goal`
两个关节名到弧度值映射的 JSON，只接受活动关节，未填写关节沿用默认值。

本次验证结果：257 个姿态下，生成模块与完整 URDF 的独立球运动学最大误差
约 `2.6e-7 m`；90 个有效姿态、167 个自碰撞姿态的判断全部一致，环境球碰撞
检测通过。默认空环境查询完成 20 次规划，路径碰撞和限位检测通过；浏览器中
已检查完整 mesh、球叠加、滑条和自动播放。原 Panda 平面约束 demo 也运行通过。
这些检查验证接入一致性，不替代对球覆盖范围的检查。

交互 demo `demo/dual_tcp_planning/run.py` 另外支持 `Original`、`All zeros`
两个初始姿态。`prepare_mcvamp.py` 同时生成 `robot_artifacts/psi_r1/zero_14dof/recipe.json`：使用同一球化模型
和 SRDF、同样的双臂 14 自由度，但将所有非活动关节固定值设为零。对应头文件
与绑定为 `psi_r1_zero.hh`、`vamp.psi_r1_zero`。全零模式下显示、TCP 计算与碰撞
检测均使用这一模型；原 `vamp.psi_r1` 的固定姿态保持不变。

自定义 recipe、生成头文件、元数据及安装包已集中管理在 `robot_artifacts/`，
详见 `../../robot_artifacts/README.md`。VAMP 子模块通过外部 registry 读取这些
变体，生成文件无需复制回子模块；分享源码时仍需包含 VAMP 的通用构建接入改动。

### 从 cuRobo 配置重新导出球化 URDF

在仓库根目录运行（需要 `PyYAML`，不需要安装 cuRobo 或 CUDA）：

```bash
python -m pip install PyYAML
python robot_description/psi_r1/convert_curobo_spheres.py
```

转换直接使用 `collision_spheres` 的 link 局部坐标球心和半径，不会重新拟合，
也不会再次应用原 collision mesh 的 origin 或 scale。本配置的球半径 buffer
为零。YAML 中的 `/home/psibot/...` 是同事机器上的路径，转换不读取这些路径，
而是使用本目录下的 `urdf/Psi_R1.local.urdf`。

输出旁的 `Psi_R1.spherized.report.json` 列出球数和没有单独配置球的 link。
所有旧 collision 都会移除；未配置球的 link 不会自动保留 mesh 或补球。
底座、两侧 arm base/link7、部分头部与传感器原有 collision 没有对应球，
手指也没有球；是否被邻近 link 的球覆盖，需叠加原 mesh 检查。

YAML 的 `self_collision_ignore` 含 151 个去重 link 对（21 个有球 link 共
210 对），本转换不将其自动导入 SRDF。该表包括屏蔽 head_link2 和所有其他
有球 link 的检测等规则，需结合实际规划范围复核。

YAML 的 cspace 列出 20 个关节，而本地完整模型包含手指和 mimic 关节；转换
不会根据 cspace 删关节、锁关节或修改默认姿态。原始球所用 URDF 的尺寸版本
无法仅从 YAML 的路径确认，因此当前产物是待验证的几何转换，不是已验证的规划模型。

若修改原始模型，需同步更新本地版本；可从仓库根目录重新生成：

```python
from pathlib import Path

urdf_dir = Path("robot_description/psi_r1/urdf")
source = (urdf_dir / "Psi_R1.urdf").read_text()
(urdf_dir / "Psi_R1.local.urdf").write_text(
    source.replace("package://psi_r1/meshes/", "../meshes/")
)
```

## ROS 2 Usage

以下命令用于 ROS 2 工作空间；McVAMP 本地加载不需要执行。

### 1. Build Package

```bash
# In workspace root directory
colcon build --packages-select psi_r1
source install/setup.bash
```

### 2. Launch Robot Display

#### Basic Display
```bash
ros2 launch psi_r1 display.launch.py
```

肩部局部校准保留 39 球总数：`shoe_home` 首帧 `body_link4/right_arm_link2` 间隙从 −0.480 mm 变为 +4.714 mm，首帧全部球几何通过，但参考 mesh 接触仍独立阻断规划。
