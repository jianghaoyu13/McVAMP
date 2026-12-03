# Robot artifacts

这里统一管理机器人专用生成代码和 Python 安装包，按「机器人 / 变体」区分不同固定姿态、活动关节集合和自由度。
原始 URDF、mesh、原始 35 球模型、腰部局部调整球模型和所有 PSI R1 SRDF 放在 `robot_description/`。双臂 14 自由度保留原始 35 球；两个 18 自由度变体共享局部调整后的 39 球，局部校准三个原始球，其余 32 球不变。编译中间缓存放在 `build/`。

轨迹 demo 的精细参考另用 `robot_description/psi_r1/urdf/Psi_R1.visual_collision.urdf`，由 `prepare_visual_collision.py` 复制原始 visual 几何生成；不进入原生球模型编译，也不使用源 URDF 的碰撞盒体。

```text
robot_artifacts/
├── registry.json                     # 变体登记表、安装包保留的基础机器人
├── robots.cmake                      # 自动生成，供 VAMP 注册模块并定位头文件
├── manage.py                         # 列出、校验、生成、打包
├── psi_r1/
│   ├── original_14dof/
│   │   ├── recipe.json               # 活动关节、固定关节值、模型与模板路径
│   │   ├── metadata.json             # 模块名、DOF、关节顺序、来源和 SHA-256
│   │   ├── codegen.json              # cricket 的生成结果与追踪数据
│   │   └── include/vamp/robots/psi_r1.hh
│   ├── zero_14dof/
│   │   ├── recipe.json
│   │   ├── metadata.json
│   │   ├── codegen.json
│   │   └── include/vamp/robots/psi_r1_zero.hh
│   ├── waist_18dof/
│   │   ├── recipe.json               # 腰部与双臂共 18 个活动关节
│   │   ├── geometry_baseline.json    # 局部球调整来源及未改动的腰部碰撞规则
│   │   ├── metadata.json
│   │   ├── codegen.json
│   │   └── include/vamp/robots/psi_r1_waist18.hh
│   └── trajectory_18dof/
│       ├── recipe.json               # 录制头部固定值；共享 robot_description 中的腰部 SRDF
│       ├── Psi_R1.trajectory18.spherized.urdf  # 共享局部调整球；派生轨迹限值
│       ├── metadata.json
│       ├── codegen.json
│       └── include/vamp/robots/psi_r1_trajectory18.hh
└── packages/
    └── <build-id>/
        ├── vamp_planner-....whl       # 可安装的 Python 二进制包
        └── package.json              # 所含变体、模块列表、头文件和 wheel 哈希
```

SRDF 源文件统一在 `robot_description/psi_r1/urdf/`：

- `Psi_R1.srdf`：原始与全零双臂 14 自由度变体共享，36 对忽略规则。
- `Psi_R1.waist18.srdf`：腰臂 18 自由度与录制轨迹 18 自由度变体共享，25 对忽略规则。

各 recipe 用相对路径引用这些源文件；变体目录不再保留 SRDF 副本。移动文件不改变其碰撞规则，生成元数据会记录新路径与内容哈希。

目前有四个 PSI R1 机器人变体，最终合并在同一个 Python 扩展 / wheel 中。
`packages/migrated_*` 保存迁移前已验证的安装包；新的构建按 UTC 时间戳和架构建立独立目录，避免覆盖之前的包。生成头文件、recipe、codegen 和元数据可以提交版本控制；
`packages/` 里的平台二进制包和归档记录默认不提交，保留在本地供安装和追溯。

## 常用命令

在仓库根目录，使用已有的 Python 环境：

```bash
python robot_artifacts/manage.py list
python robot_artifacts/manage.py verify
```

重新生成所有登记变体（需要先构建 `build/cricket/fkcc_gen`）：

```bash
python robot_artifacts/manage.py generate
# 也可只生成一个，或通过 --generator 指定生成器路径：
python robot_artifacts/manage.py generate psi_r1/zero_14dof
```

生成过程会同步更新 `codegen.json`、`metadata.json` 和 `robots.cmake`。
修改模型、SRDF、模板、recipe 或头文件后，`verify` 会指出过期产物；重新生成并验证后再打包，避免使用不匹配的模型与二进制。

构建安装包（不会自动安装到环境）：

```bash
conda activate mcvamp
python robot_artifacts/manage.py build
# 默认使用当前 Python；可以指定解释器和编译并行数：
python robot_artifacts/manage.py build --python /path/to/python --jobs 2
```

默认打包所有登记变体，并保留 `registry.json` 中的 Panda、双 Panda。也可以 `build psi_r1/zero_14dof` 只选一个变体；这样的包不包含其他 PSI R1 模块。要同时使用双 TCP 规划和轨迹重规划 demo，应安装包含全部四个变体的完整包。
安装时选择某个归档目录里的明确 wheel 文件，执行 `python -m pip install --no-deps --force-reinstall <wheel路径>`。

VAMP 通过 `VAMP_EXTERNAL_ROBOT_CONFIG` 读取 `robots.cmake`。当前 checkout默认查找相邻的 `../robot_artifacts/robots.cmake`；管理脚本构建时也会显式传入绝对路径，因此无需再把自定义头文件复制到 `vamp/src/impl/vamp/robots/`。

## 新增姿态或自由度变体

1. 新建目录，例如 `psi_r1/torso_18dof/`，只复制现有的 `recipe.json` 作为起点。
2. 设置唯一的 `name`（C++ 结构体名）和 `module_name`（Python 模块名），调整`active_joints` 和 `default_configuration`。模型、SRDF、模板路径相对于 recipe 所在目录，`output` 对应 `include/vamp/robots/<module_name>.hh`。
3. 在 `registry.json` 的 `variants` 中登记新的 `id` 和说明。
4. 运行 `manage.py generate <id>`、`verify <id>`，再 `build` 打包。
5. 对照完整 URDF 检查该变体的运动学、碰撞检测、关节顺序和规划，再添加到demo 的任务配置。扩大活动关节范围时，应重新检查适用的 SRDF 忽略对。

同一个模块名不能同时代表两组不同的固定关节或自由度。新增变体不需要再逐项修改 VAMP 的模块登记列表；它由登记表和 recipe 自动生成。活动关节角度、起终点是运行时输入，日常修改这些值不需要重新生成或编译。

`robot_description/psi_r1/prepare_mcvamp.py` 负责重新准备目前两套标准 PSI R1 recipe 和共享 SRDF，不会覆盖另外登记的变体目录。只改某个自定义变体时，直接修改它自己的 recipe 即可。
