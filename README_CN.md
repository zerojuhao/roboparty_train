# roboparty_train

[English](README.md) | [中文](README_CN.md)

面向 RP1、RPO 的策略训练仓库，使用 Isaac Lab 3.0、Newton/MJWarp 和本地修改的 RSL-RL，包含 AMP、Parkour/SSR、UFO/PUFO 和 BeyondMimic。

## 仓库结构

```text
robolab/robolab/       机器人配置、任务、传感器和工具函数
robolab/scripts/       训练、导出、MuJoCo sim2sim 和诊断工具
rsl_rl/rsl_rl/             修改后的算法和 runner
robolab/robolab/data/  本地机器人资产与统一动作数据
```

源码目录由本仓库直接管理，不是 Git submodule。Isaac Lab 单独安装；`IsaacLab/`、`IsaacLab-3.0/`、`project_ops/`、日志、checkpoint 和本地数据包不上传。机器人资产与统一后的训练动作统一放在每份 checkout 的 `robolab/robolab/data/` 下。

## 环境与安装

当前环境使用 Linux、NVIDIA GPU、Python 3.12 和官方 Isaac Lab 3.0 的 `uv` 源码树。参见 [SDK 官方安装指南](https://isaac-sim.github.io/IsaacLab/release/3.0.0/source/setup/installation/index.html)。请把未修改的 `v3.0.0` 放到旁边的 `IsaacLab-3.0/`。不要改 Isaac Lab 源码；任务和算法只改 `robolab` 与 `rsl_rl`。

仓库根目录的 `pyproject.toml` 依赖 `isaaclab-dev[ov,importers]`、可编辑的 `robolab`，以及本仓库的 `rsl-rl-lib`。把虚拟环境放到 data 盘后，在仓库根目录 `uv run` 即可，不必再设 `PYTHONPATH` 或在脚本里写死路径。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export UV_PROJECT_ENVIRONMENT=/data/zym/uv/roboparty/.venv
cd /path/to/roboparty_train
uv sync
```

仓库已经包含下面的机器人资产和统一动作数据。检出仓库后即可使用约定的数据路径导入任务配置并开始训练。

## 统一数据集

`robolab/robolab/data` 是 checkout 内的数据根目录，统一 NPZ 数据包和机器人资源都存放在这里。数据搜索顺序为 `--data_root`、`ROBO_TRAIN_DATA_ROOT`、本地 `robolab/robolab/data`。

```text
robolab/robolab/data/
  robots/roboparty/rp1/  训练配置使用的 RP1 描述文件（URDF、MJCF、网格）
  robots/rp1/            RP1 MJCF、简单地形、编译物理 JSON、网格
  robots/rpo/            RPO URDF、MJCF、网格
  motions/
    rp1/                  RP1 AMP、Parkour、SSR；UFO/PUFO 的行走类动作
    rp1_action/           UFO/PUFO 使用的 RP1 动作与手势片段
    rpo/                  RPO AMP、Parkour、BeyondMimic
    rp1_lafan/            UFO/PUFO 的 LAFAN 片段，不再嵌套 npz/ 或使用 JSON 清单
```

训练数据统一为 `roboparty_motion_v1` NPZ，使用 `allow_pickle=False` 读取。元数据包含 `format`、`fps`、`quaternion_order="xyzw"`、`joint_order="urdf"`、`joint_names`。单位四元数为 `[0, 0, 0, 1]`。

关节按 URDF 中非固定关节的声明顺序排列，不依赖 PhysX 或求解器的隐式顺序。机器人配置明确采用相同顺序，加载器按名字校验并在启动时映射。

| 数据类型 | 数组字段 |
| --- | --- |
| 公共字段 | `joint_pos` |
| AMP | `root_pos_w`、`root_quat_w`、`key_body_pos_w`、`key_body_names`、`loop_mode` |
| 全身跟踪 | `joint_vel`、`body_names`、`body_pos_w`、`body_quat_w`、`body_lin_vel_w`、`body_ang_vel_w` |

位置单位为米，关节角度为弧度，世界坐标系速度保留来源语义。全身数据的第一个身体为 `base_link`。AMP 保留原有前向差分速度算法和关键身体位置，不凭空补全缺失的全身轨迹。转换不重新重定向、不重采样、不平滑动作；NPZ 压缩无损。

UFO/PUFO 直接读取 `motions/rp1_lafan/`、`motions/rp1/` 和 `motions/rp1_action/` 下的 NPZ，各目录选用的片段由 [lafan_selected.py](robolab/robolab/tasks/manager_based/ufo/lafan_selected.py) 列出；从每个文件获取关节和 link 名称、帧率及四元数约定。可用 `UFO_MOTION_DIR` 或训练参数 `--motion_dir` 指定其他目录；导出和 sim2sim 使用 `--motion-dir`。旧 manifest 路径参数仍可作为目录别名，但不再读取 JSON 清单。后缀同为 `.npz` 不代表四元数和关节排列兼容。

请使用外部工具完成动作重定向，并在训练前准备符合上述规范的 NPZ 数据。历史重定向、CSV/PKL 处理和一次性迁移脚本已移除。训练运行时的数据校验与按名称映射仍由 [motion_npz.py](robolab/robolab/utils/motion_npz.py) 提供；该模块不会重新重定向、补全缺失轨迹或猜测来源数据的排列约定。

仓库跟踪的数据集共 175 段动作，总计约 67 MiB：

| 目录 | 动作数 | NPZ 体积 |
| --- | ---: | ---: |
| `rp1` | 46 | 1.7 MiB |
| `rp1_action` | 41 | 0.7 MiB |
| `rpo` | 33 | 2.1 MiB |
| `rp1_lafan` | 55 | 62.5 MiB |

这些文件应放在 `robolab/robolab/data/motions/`。运行时不需要原始动作、中间 PKL、数据集 JSON 清单或重复备份。机器人资产放在同级的 `robots/` 目录，其中物理配置和地形 JSON 仍然需要保留。

动作数据不自动适用源码许可证。[Ubisoft LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) 使用 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) 许可。重定向不会消除上游许可限制，发布修改后的动作数据前需确认再分发权利；其他目录中的 LAFAN 衍生片段同样需要确认。

## 训练

在仓库根目录训练，入口是 `robolab/scripts/rsl_rl/train.py`。常用任务：`RP1-AMP`、`RP1-AMP-Soft`、`RP1-Parkour`、`RP1-SSR`、`RP1-UFO`、`RP1-PUFO`、`RPO-AMP`、`RPO-Parkour`。

`RP1-AMP-Soft` 合并了 Interaction 和 Mixed，沿用当前 Mixed 的共享 actor、指令环境全身判别器、柔顺环境下肢判别器。配置统一在 `rp1_amp_soft_env_cfg.py`，新日志写入 `rp1_amp_soft`。旧任务名保留为别名并保留原日志目录；用 `RP1-AMP-Soft-Play --checkpoint /绝对路径/model_N.pt` 播放 checkpoint，续训同样支持绝对 checkpoint 路径。更早版本的观测格式不做迁移。

交互环境由 `sustained_standing_push` 事件施加外部载荷：手臂各 link 上的点力、躯干水平拉力、躯干偏航力矩，以及直接作用在手臂关节上的力矩，手臂和躯干各自独立计时。每次载荷持续时间在 0–7 s 内随机，并且总是突然撤除，因此策略也会遇到极短的接触和突然卸载。每次 reset 会重新缩放关节摩擦和电枢惯量，并重新抽取一个策略不可见的关节零位偏移；link 质量在启动时缩放。具体范围在 `SoftEventCfg` 中配置。actor 带有本体感知的速度估计器和力估计器，与策略使用同一批 rollout 训练。

```bash
export UV_PROJECT_ENVIRONMENT=/data/zym/uv/roboparty/.venv
uv run python robolab/scripts/rsl_rl/train.py \
  --task RP1-AMP --num_envs 1024 --device cuda:0 \
  --visualizer none --logger tensorboard physics=newton_mjwarp
```

多 GPU 示例，`num_envs` 是每个进程的环境数：

```bash
export UV_PROJECT_ENVIRONMENT=/data/zym/uv/roboparty/.venv
uv run python -m torch.distributed.run --standalone --nproc_per_node=8 \
  robolab/scripts/rsl_rl/train.py --task RP1-PUFO \
  --num_envs 1024 --device cuda --distributed --visualizer none --logger tensorboard \
  physics=newton_mjwarp
```

兼容的训练使用 `--resume --load_run RUN --checkpoint model_N.pt` 续训。URDF 顺序迁移会改变 AMP 判别器输入，包括上半身输入。旧 AMP/Parkour/SSR/BeyondMimic checkpoint 在显式迁移前会被 runner 拒绝加载，不能仅凭张量维度相同就直接续训。新规则应从新训练开始；已运行进程不会自动迁移。

RP1 UFO 与 PUFO 共用 `lafan_selected.py` 中的动作选择：筛选后的 40 条 LAFAN 动作，加上 RP1 行走类动作和动作片段。UFO 仍是无视觉的平面任务，使用统一的地形接触奖励、本体偏航坐标系速度估计器以及 heading/velocity context critic；PUFO 在此基础上增加深度图和地形分支。world model 与 MBFB 想象部分已移除，UFO 不再使用想象 rollout 训练。`RP1-UFO` 在 1024 个环境下，训练开始时显存峰值约 32 GB；32 GB 显存的卡上请减少环境数。

## 测试与导出

使用绝对 checkpoint 路径，避免日志根目录歧义：

```bash
export UV_PROJECT_ENVIRONMENT=/data/zym/uv/roboparty/.venv
uv run python robolab/scripts/rsl_rl/export_amp_deploy.py --checkpoint /path/to/run/model_N.pt
uv run python robolab/scripts/rsl_rl/export_parkour_deploy.py --checkpoint /path/to/run/model_N.pt
uv run python robolab/scripts/rsl_rl/export_pufo_deploy.py \
  --load_run /path/to/pufo_run --checkpoint model_N.pt --motion dance1_subject2
```

PUFO 导出还需要对应训练配置和动作数据。

MuJoCo sim2sim 验证脚本位于 `robolab/scripts/mujoco/`，应选择与策略任务及部署接口匹配的入口，参数见各脚本的 `--help`。`sim2sim_rp1_amp.py` 和 `sim2sim_rp1_pufo.py` 读取训练 checkpoint 及该次运行保存的 `params/`；`sim2sim_rp1_ufo.py` 读取 `export_ufo_deploy.py` 的导出目录；`sim2sim_rp1_parkour.py` 读取导出的深度编码器和 actor 两个 ONNX。这四个入口离屏渲染（`MUJOCO_GL=egl`，Parkour 使用 `--headless`）并可输出视频。RPO 的脚本会打开交互式窗口，需要显示器。

RP1 的入口统一使用 `robolab.utils.mujoco_actuators.RoboPartyMujocoActuator`，实际实例化训练端的 `RoboPartyActuator`，复用 PD、扭矩随转速衰减及制动逻辑；标称评估关闭执行器延迟和随机前馈扭矩。AMP 与 PUFO 使用训练运行保存的机器人配置；Parkour 可用 `--env-config params/env.yaml`，否则读取 `--checkpoint` 所属运行的配置，均未指定时使用当前 `roboparty.py` 默认值。

MJCF 与编译物理资源位于 `robolab/robolab/data/robots/rp1/mjcf/`：`rp1_simple_terrain/` 保存地形，`robot_24dof_newton_physics.json` 保存非随机化模型编译后的碰撞、接触和求解器参数。公共工具 `robolab.utils.mujoco_physics` 不加载 checkpoint；电机限幅由 URDF 和传入的执行器配置解析。其他任务可使用同一工具加载自己的物理资产，不会自动套用 PUFO 参数。`sim2sim_rp1_pufo.py` 和 `sim2sim_rp1_ufo.py` 可用 `--physics-asset PATH` 选择其他资产。可从非随机化、单机器人加地面的 Newton 模型执行 `scripts/tools/export_mujoco_physics.py --model MODEL.mjb --urdf ROBOT.urdf --output ASSET.json --physics-dt SECONDS` 重新生成物理 JSON。

地形资产 `rp1_simple_terrain/rp1_simple_terrain.xml` 与 `rp1_simple_terrain/meta.json` 是预生成的，旧的服务器专用地形导出脚本已移除。地形元数据提供重置位置和地形描述，`robot_24dof_newton_physics.json` 提供 Newton 的碰撞、接触和求解器参数；两个 JSON 使用缩进格式保存。上述物理导出工具只生成物理 JSON，不生成地形。使用时需从机器人资源包安装两个地形文件；不依赖外部 UFO 代码目录。

Isaac Lab 3 中，`effort_limit_sim` 是仿真关节限幅的旧字段，并不直接等同于显式执行器内部的扭矩限幅；需要内部限幅时应明确配置 `actuator_effort_limit`。本次资源整理不修改训练电机参数。

读取执行器力矩请使用 `articulation.actuators.applied_effort`；在 Isaac Lab 3 中 `ArticulationData.applied_torque` 是指向同一缓冲区的弃用别名。AMP 环境另外维护 `env.torque_ratio_peak`，即当前策略步内各物理子步上 |施加力矩| / 力矩上限 的峰值，供 `joint_torque_saturation_l2` 读取。

## 脚本用途

下表路径相对于 `robolab/scripts/`。独立诊断工具没有被训练代码导入，不代表没有用途。这里说明用途和维护建议，不代表所有旧 GUI 入口都已在当前 Newton 环境验证通过。

| 入口 | 用途与维护建议 |
| --- | --- |
| `rsl_rl/train.py`、`rsl_rl/play.py`、`rsl_rl/export_*_deploy.py` | 主要训练、仿真回放和 CPU 策略导出入口，保留。 |
| `smoke_newton_env.py` | 不启动 PPO，直接创建、重置、步进环境，检查观测和奖励是否有限；还可检查 Parkour 碰撞体、PUFO 接触和单帧深度回放重建。建议保留用于回归。 |
| `tools/export_mujoco_physics.py` | 从标称编译模型重新生成碰撞、接触和求解器 JSON。不是每次运行都调用，但更新物理资产时仍需要，建议保留。 |
| `tools/list_envs.py` | 列出本仓库注册的任务 ID，不启动 Kit。 |
| `tools/visualize_robot.py`、`tools/visualize_terrain.py`、`tools/visualize_depth_domain_randomization.py` | 检查机器人关节/身体顺序、地形和相机噪声，作为可选诊断工具保留；目前使用 AppLauncher 场景。 |
| `bind_gpu_local_rank.py` | 可选 torchrun 包装器，将各进程绑定到对应 GPU 附近的 CPU；依赖显式 `CUDA_VISIBLE_DEVICES` 和 Linux NUMA 拓扑。 |
| `mujoco/sim2sim_*.py` | 各任务的 MuJoCo 部署验证入口，观测和动作接口不同。RP1 的 AMP、UFO、PUFO 入口可离屏运行；RPO 的入口需要显示器，尚未针对当前策略重新验证。 |

GPU 环境冒烟测试：

```bash
export UV_PROJECT_ENVIRONMENT=/data/zym/uv/roboparty/.venv
uv run python robolab/scripts/smoke_newton_env.py \
  --task RP1-AMP --num_envs 2 --steps 4 --device cuda:0
```

## 参考项目

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab)
- [Newton](https://github.com/newton-physics/newton)
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
- [MuJoCo](https://github.com/google-deepmind/mujoco)
