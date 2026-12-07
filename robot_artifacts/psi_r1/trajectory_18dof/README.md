# 录制轨迹专用 PSI R1：18 自由度、腰部局部球调整

`psi_r1_trajectory18` 复用 `robot_description/psi_r1/urdf/Psi_R1.waist18.spherized.urdf` 的 39 球：局部校准腰部两个球和躯干上部一个球，其他 32 个原始球不变。18 个活动关节为踝、膝、躯干 pitch/yaw、左臂 1–7、右臂 1–7；头部固定为录制常值，手指零位。两个 14 自由度变体继续使用原始 35 球。

`replanning/prepare.py` 从共享局部调整 URDF 派生录制变体，仅再调整轨迹实验的位置和速度限值、资源路径及固定关节配置。`geometry_baseline.json` 保存来源、局部调整报告哈希、逐 link 球数、限值和 SRDF 推导记录；运行时检查实际 wheel 的完整球 FK，拒绝过期模型。

SRDF 与普通腰臂变体共享 `robot_description/psi_r1/urdf/Psi_R1.waist18.srdf`：25 对忽略、恢复的 11 对继续检测。局部外观表面覆盖已经检查，完整实体和实机碰撞校准仍未完成；剩余起点拒绝需明确报告，不生成虚假的节拍结论。

生成与审计步骤见相邻 `waist_18dof/README.md`；实验入口见 `demo/diaplay_trajctory/replanning/README.md`。诊断页支持原始/调整球切换。模型改变后必须重新审计，旧报告的首次重叠时间不会作为当前模型结果复用。

`templates/weighted_fk.hh` 包含上游运动学模板并派生加权代价，不复制其实现：腰部四轴角差乘 2，双臂乘 1，按欧氏范数累计路径长度。AORRTC 与简化共同调用该 `Robot::cost`，几何和限位不变。更改该模板后重新 generate/build/install；运行时用已知路径探针检查实际安装的边代价。
