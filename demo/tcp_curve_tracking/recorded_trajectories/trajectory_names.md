# Lining R1 轨迹文件命名与用途

## 命名规则

文件名采用 `<对象>_<动作或层位>_<编号>.yaml`，只保留必要字段：

- `shoe` 是鞋盒搬运；`carton` 是补纸箱；`push` 是推箱；`link` 是衔接。
- `upper/lower` 区分上下层；`pick/place/push` 分别表示抓取、放置、推箱。
- `shoe_upper_1～4` 是上层鞋盒放置序号；`shoe_lower_1～3` 是下层轨迹分组。
- `back` 表示对应回程，`home` 表示返回鞋盒抓取位；`link_来源_目标` 表示衔接方向。
- 文件名不写时长、算法版本或日期，避免每次调速都修改程序引用。
- `shoe_upper_*` 的末点是放置前预备位，不包含模型执行的鞋盒释放动作。

`trajactory_config.yaml` 是参数配置，不是轨迹；为保持现有部署与 launch 接口，本轮不更名。

## 上下游边界

行为树通过 ExecuteOperation 下发业务动作（例如 move_to_location）、目标格口、placement_index。
lining_r1 选择内部路由（例如 A2B_2），加载对应文件，完成启动适配、在线衔接及执行编排。
本轮只改文件命名与解析，不改业务动作、路由 ID、话题、Action 或速度参数键。

程序直接指定新文件名，A2B 按编号拼成 `shoe_upper_<编号>.yaml`；不读取别名配置。
本文的新旧名称表仅供人工迁移和 review，不参与运行。
动态编号大于 4 时仍支持 `shoe_upper_<编号>.yaml`。

## 文件对照

| 原文件名 | 新文件名 | 用途 |
| --- | --- | --- |
| `r1_body_lift.yaml` | `shoe_lift.yaml` | 鞋盒抓取后抬升，衔接上层搬运 |
| `r1_body_lift_lower.yaml` | `shoe_lift_lower.yaml` | 鞋盒抓取后腰腿调整，衔接下层搬运 |
| `r1_a2b_1.yaml` | `shoe_upper_1.yaml` | 鞋盒抓取后到上层第 1 个放置预备位（A2B_1） |
| `r1_a2b_2.yaml` | `shoe_upper_2.yaml` | 鞋盒抓取后到上层第 2 个放置预备位（A2B_2） |
| `r1_a2b_3.yaml` | `shoe_upper_3.yaml` | 鞋盒抓取后到上层第 3 个放置预备位（A2B_3） |
| `r1_a2b_4.yaml` | `shoe_upper_4.yaml` | 鞋盒抓取后到上层第 4 个放置预备位（A2B_4） |
| `r1_b2a.yaml` | `shoe_home.yaml` | 上层放置预备位返回鞋盒抓取位（B2A） |
| `r1_a_to_lower_layer1.yaml` | `shoe_lower_1.yaml` | 鞋盒抓取后到下层 layer1 放置位 |
| `r1_lower_layer1_to_a.yaml` | `shoe_lower_1_back.yaml` | 下层 layer1 放置位返回鞋盒抓取位 |
| `r1_a_to_lower_layer2.yaml` | `shoe_lower_2.yaml` | 鞋盒抓取后到下层 layer2 放置位 |
| `r1_lower_layer2_to_a.yaml` | `shoe_lower_2_back.yaml` | 下层 layer2 放置位返回鞋盒抓取位 |
| `r1_a_to_lower_layer3.yaml` | `shoe_lower_3.yaml` | 鞋盒抓取后到下层 layer3 放置位；当前流程未启用 |
| `r1_lower_layer3_to_a.yaml` | `shoe_lower_3_back.yaml` | 下层 layer3 放置位返回鞋盒抓取位；当前流程未启用 |
| `01_r1_carton_pick_upper_approach_body.yaml` | `carton_upper_pick.yaml` | 上层补纸箱：接近取箱位 |
| `02_r1_carton_pick_upper_lift_retract_to_chest_body.yaml` | `carton_upper_lift.yaml` | 上层补纸箱：抬起并收至胸前 |
| `03_r1_carton_place_upper_advance_lower_body.yaml` | `carton_upper_place.yaml` | 上层补纸箱：前伸下放 |
| `04_r1_carton_place_upper_retreat_body.yaml` | `carton_upper_retract.yaml` | 上层补纸箱：放箱后撤臂 |
| `05_r1_carton_pick_lower_approach_body.yaml` | `carton_lower_pick.yaml` | 下层补纸箱：接近取箱位 |
| `06_r1_carton_pick_lower_lift_retract_to_chest_body.yaml` | `carton_lower_lift.yaml` | 下层补纸箱：抬起并收至胸前 |
| `07_r1_carton_place_lower_advance_lower_body.yaml` | `carton_lower_place.yaml` | 下层补纸箱：前伸下放 |
| `08_r1_carton_place_lower_retreat_body.yaml` | `carton_lower_retract.yaml` | 下层补纸箱：放箱后撤臂 |
| `09_r1_carton_carry_lower_to_upper_body.yaml` | `carton_lower_to_upper.yaml` | 抱箱从低位切换到高位；保留文件，不新增流程入口 |
| `10_r1_carton_carry_upper_to_lower_body.yaml` | `carton_upper_to_lower.yaml` | 抱箱从高位切换到低位；保留文件，不新增流程入口 |
| `r1_upper_fist_configguard_v2_push_return.yaml` | `push_upper.yaml` | 上层握拳推箱及返回 |
| `r1_upper_push_return_to_lower_push_start_clearance_v2.yaml` | `link_push_upper_lower.yaml` | 上层推箱末点到下层推箱起点 |
| `r1_shoebox_layer1_initial_to_upper_push_start.yaml` | `link_lower1_push_upper.yaml` | 鞋盒下层 layer1 起始姿态到上层纸箱推箱起点 |
| `r1_shoebox_layer2_initial_to_upper_push_start.yaml` | `link_lower2_push_upper.yaml` | 鞋盒下层 layer2 起始姿态到上层纸箱推箱起点 |
| `r1_lower_fist_configguard_v2_push_return.yaml` | `push_lower.yaml` | 下层握拳推箱及返回 |
| `r1_lower_push_return_to_upper_push_start_clearance_v2.yaml` | `link_push_lower_upper.yaml` | 下层推箱末点到上层推箱起点 |
| `r1_shoebox_layer1_initial_to_lower_push_start.yaml` | `link_lower1_push_lower.yaml` | 鞋盒下层 layer1 起始姿态到下层纸箱推箱起点 |
| `r1_shoebox_layer2_initial_to_lower_push_start.yaml` | `link_lower2_push_lower.yaml` | 鞋盒下层 layer2 起始姿态到下层纸箱推箱起点 |
| `r1_a2b_start_to_lower_push_start.yaml` | `link_shoe_start_push_lower.yaml` | 鞋盒上层搬运起点到下层纸箱推箱起点 |
| `r1_carton_lower_retreat_to_b2a_end.yaml` | `link_carton_lower_home.yaml` | 下层补箱撤臂末点到鞋盒抓取位 |
| `r1_lower_layer1_start_to_lower_pick_start.yaml` | `link_lower1_carton_lower.yaml` | 鞋盒下层 layer1 起始姿态到下层补箱取箱起点 |
| `r1_lower_layer2_start_to_lower_pick_start.yaml` | `link_lower2_carton_lower.yaml` | 鞋盒下层 layer2 起始姿态到下层补箱取箱起点 |
| `r1_lower_push_return_to_lower_pick_start.yaml` | `link_push_lower_carton_lower.yaml` | 下层推箱末点到下层补箱取箱起点 |

## 更新和部署

1. 重新编译/安装 lining_r1（C++、Python 和新名称轨迹文件），再重启相关节点。
2. 默认加载顺序：机内目录新名 → 包内新名。自定义 trajectory_dir 仍保持原先不自动回退包内的规则。
3. 不再识别旧名，也不自动搬走或覆盖旧文件；部署前应备份现场标定轨迹并按本表改名。需要创建缺失编号时只生成新名。
4. 机内若只有旧名，默认目录下会回退包内新名；必须检查实际加载路径，避免将包内默认轨迹误当作现场标定轨迹。
5. 本轮没有启用原先未接入的 layer3 或抱箱跨层轨迹，也没有修改其安装/流程启用状态。
6. 参数配置、first_frames.yaml、恢复状态中的 A2B/B2A 等路由标识不需要改。外部工具若直接传文件路径，需要按本表更新。

本轮仅完成静态一致性检查；既有轨迹测试已更新文件路径，旧名兼容专用测试随兼容模块撤除。未运行本地编译、CTest 或机器人动作。
