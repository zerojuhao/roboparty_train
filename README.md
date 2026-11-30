# roboparty_train

[English](README.md) | [中文](README_CN.md)

RP1 and RPO policy training with Isaac Lab 3.0, Newton/MJWarp, and a locally modified RSL-RL. Tasks include AMP, Parkour/SSR, UFO/PUFO, and BeyondMimic.

## Repository

```text
robolab/robolab/       Robot definitions, tasks, sensors, and utilities
robolab/scripts/       Training, export, MuJoCo sim2sim, and diagnostic tools
rsl_rl/rsl_rl/             Modified algorithms and runners
robolab/robolab/data/  Local robot assets and unified motion data
```

Source directories are ordinary tracked directories, not Git submodules. Isaac Lab is installed separately. `IsaacLab/`, `IsaacLab-3.0/`, `project_ops/`, logs, checkpoints, and the local data bundle are excluded from Git. The robot assets and unified training motions are kept together under `robolab/robolab/data/` for each checkout.

## Installation

The current environment uses Linux, NVIDIA GPUs, Python 3.12, and the official Isaac Lab 3.0 `uv` checkout. Follow the [SDK installation guide](https://isaac-sim.github.io/IsaacLab/release/3.0.0/source/setup/installation/index.html). Place an unmodified `v3.0.0` tree at `IsaacLab-3.0/` next to this repository. Do not patch Isaac Lab; task and algorithm changes belong in `robolab` and `rsl_rl`.

The repo-root `pyproject.toml` depends on `isaaclab-dev[ov,importers]`, editable `robolab`, and this repository's `rsl-rl-lib`. Put the virtualenv on a data disk so `uv run` from the repo root finds the packages without `PYTHONPATH` or script path hacks.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export UV_PROJECT_ENVIRONMENT=/data/zym/uv/roboparty/.venv
cd /path/to/roboparty_train
uv sync
```

The repository includes the robot assets and unified datasets below. A checkout therefore has the expected runtime paths before importing task configurations or starting training.

## Motion Data

`robolab/robolab/data` is the checkout-local data root. The unified NPZ bundle and robot resources are stored there. Data lookup order is `--data_root`, `ROBO_TRAIN_DATA_ROOT`, then this local data root.

```text
robolab/robolab/data/
  robots/roboparty/rp1/  RP1 description used by the training configs (URDF, MJCF, meshes)
  robots/rp1/            RP1 MJCF, simple terrain, compiled physics JSON, and meshes
  robots/rpo/            RPO URDF, MJCF, and meshes
  motions/
    rp1/                  RP1 AMP, Parkour, and SSR; locomotion clips for UFO/PUFO
    rp1_action/           RP1 action and gesture clips for UFO/PUFO
    rpo/                  RPO AMP, Parkour, and BeyondMimic
    rp1_lafan/            UFO/PUFO LAFAN clips (no nested directory or JSON index)
```

All training clips use `roboparty_motion_v1` NPZ with `allow_pickle=False`. Metadata includes `format`, `fps`, `quaternion_order="xyzw"`, `joint_order="urdf"`, and `joint_names`. Identity rotation is `[0, 0, 0, 1]`. Joint columns follow non-fixed URDF declaration order; robot configurations explicitly select this order. Loaders validate names and map columns once at startup.

| Track | Arrays |
| --- | --- |
| Common | `joint_pos` |
| AMP | `root_pos_w`, `root_quat_w`, `key_body_pos_w`, `key_body_names`, `loop_mode` |
| Full-body | `joint_vel`, `body_names`, `body_pos_w`, `body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w` |

Positions are metres, joint angles radians, and world-space velocities retain source semantics. Full-body tracks put `base_link` first. AMP retains its forward-difference velocity calculation and key-body measurements. Conversion does not invent missing body tracks, retarget, resample, or smooth motions. NPZ compression is lossless.

UFO/PUFO read NPZ files directly from `motions/rp1_lafan/`, `motions/rp1/`, and `motions/rp1_action/`; [lafan_selected.py](robolab/robolab/tasks/manager_based/ufo/lafan_selected.py) names the clips used from each directory. Each file supplies its own joint/body names, fps and quaternion convention. Override the directory with `UFO_MOTION_DIR` or training's `--motion_dir`; export and sim2sim use `--motion-dir`. Old manifest path arguments remain accepted as directory aliases, but no JSON index is read. A `.npz` extension alone does not establish compatible conventions.

Retarget motions with external tools and prepare NPZ files that follow the schema above before training. Legacy retargeting, CSV/PKL preparation, and one-time migration scripts have been removed. Runtime validation and name-based mapping remain in [motion_npz.py](robolab/robolab/utils/motion_npz.py); this module does not retarget motions or infer missing tracks or source conventions.

The tracked dataset contains 175 clips, approximately 67 MiB in total:

| Directory | Clips | NPZ Size |
| --- | ---: | ---: |
| `rp1` | 46 | 1.7 MiB |
| `rp1_action` | 41 | 0.7 MiB |
| `rpo` | 33 | 2.1 MiB |
| `rp1_lafan` | 55 | 62.5 MiB |

These files belong under `robolab/robolab/data/motions/`. Original motions, intermediate PKLs, dataset JSON indexes, and duplicate backups are not needed at runtime. Robot assets belong under the sibling `robots/` directory; their physics and terrain JSON files are still required.

Motion data does not inherit the source-code license. [Ubisoft LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) is released under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Retargeting does not remove upstream restrictions; confirm redistribution rights before publishing modified motion data. This also applies to LAFAN-derived clips stored in other folders.

## Training

Train from the repository root. The entry point is `robolab/scripts/rsl_rl/train.py`. Common task IDs: `RP1-AMP`, `RP1-AMP-Soft`, `RP1-Parkour`, `RP1-SSR`, `RP1-UFO`, `RP1-PUFO`, `RPO-AMP`, `RPO-Parkour`.

`RP1-AMP-Soft` consolidates Interaction and Mixed using the current Mixed behavior: one actor, a full-body discriminator for commanded environments, and a lower-body discriminator for compliance environments. Configuration lives in `rp1_amp_soft_env_cfg.py`; new runs use `rp1_amp_soft`. Old task IDs remain aliases with their original log directories. Play a checkpoint with `RP1-AMP-Soft-Play --checkpoint /absolute/path/model_N.pt`; resuming also accepts absolute checkpoint paths. Older observation formats are not migrated.

Interaction environments receive external loads from the `sustained_standing_push` event: point forces on the arm links, horizontal torso pulls, torso yaw torques, and direct arm-joint torques, on independent arm and torso schedules. Each load lasts a random 0-7 s and is always released abruptly, so the policy also sees very short contacts and sudden unloading. Joint friction and armature are rescaled and a hidden joint setpoint offset is redrawn at every reset; link masses are rescaled at startup. The ranges are set in `SoftEventCfg`. The actor includes proprioceptive velocity and force estimators trained from the same rollouts.

```bash
export UV_PROJECT_ENVIRONMENT=/data/zym/uv/roboparty/.venv
uv run python robolab/scripts/rsl_rl/train.py \
  --task RP1-AMP --num_envs 1024 --device cuda:0 \
  --visualizer none --logger tensorboard physics=newton_mjwarp
```

Multi-GPU example (`num_envs` per worker):

```bash
export UV_PROJECT_ENVIRONMENT=/data/zym/uv/roboparty/.venv
uv run python -m torch.distributed.run --standalone --nproc_per_node=8 \
  robolab/scripts/rsl_rl/train.py --task RP1-PUFO \
  --num_envs 1024 --device cuda --distributed --visualizer none --logger tensorboard \
  physics=newton_mjwarp
```

Resume compatible runs with `--resume --load_run RUN --checkpoint model_N.pt`. The URDF migration changes AMP discriminator inputs, including upper-body inputs. Legacy AMP/Parkour/SSR/BeyondMimic checkpoints are rejected until explicitly migrated; equal tensor dimensions do not imply compatible joint semantics. Start a new run for the new convention. Running processes are not migrated automatically.

RP1 UFO and PUFO share the motion selection in `lafan_selected.py`: a 40-clip LAFAN subset plus RP1 locomotion and action clips. UFO remains a flat, non-visual task with the shared terrain-contact reward terms, proprioceptive yaw-frame velocity estimator, and heading/velocity context critics; PUFO adds the depth and terrain branches. The world-model and MBFB imagination stack has been removed, so UFO trains without imagined rollouts. At 1024 environments `RP1-UFO` peaks at about 32 GB of GPU memory when training starts; use fewer environments on 32 GB cards.

## Evaluation and Export

Use absolute checkpoint paths to avoid ambiguity between log roots:

```bash
export UV_PROJECT_ENVIRONMENT=/data/zym/uv/roboparty/.venv
uv run python robolab/scripts/rsl_rl/export_amp_deploy.py --checkpoint /path/to/run/model_N.pt
uv run python robolab/scripts/rsl_rl/export_parkour_deploy.py --checkpoint /path/to/run/model_N.pt
uv run python robolab/scripts/rsl_rl/export_pufo_deploy.py \
  --load_run /path/to/pufo_run --checkpoint model_N.pt --motion dance1_subject2
```

PUFO export also needs saved run configuration and motion data.

MuJoCo sim2sim checks live under `robolab/scripts/mujoco/`; pick the entry point that matches the policy's task and deployment contract, and see each script's `--help`. `sim2sim_rp1_amp.py` and `sim2sim_rp1_pufo.py` load a training checkpoint together with the run's saved `params/`, `sim2sim_rp1_ufo.py` takes an `export_ufo_deploy.py` output directory, and `sim2sim_rp1_parkour.py` takes the exported depth-encoder and actor ONNX graphs. These four render offscreen (`MUJOCO_GL=egl`; `--headless` for Parkour) and can write videos. The RPO scripts open an interactive viewer and need a display.

The RP1 entry points use `robolab.utils.mujoco_actuators.RoboPartyMujocoActuator`, which instantiates the training `RoboPartyActuator` for PD, torque-speed rolloff, and braking, with actuator delay and random feed-forward torque disabled for nominal evaluation. AMP and PUFO read the robot configuration saved with the run; Parkour accepts `--env-config params/env.yaml`, otherwise uses the `--checkpoint` run's configuration, and falls back to the current `roboparty.py` defaults.

MJCF and compiled physics assets live in `robolab/robolab/data/robots/rp1/mjcf/`: `rp1_simple_terrain/` contains the terrain, and `robot_24dof_newton_physics.json` contains nominal compiled collision/contact/solver data. The shared `robolab.utils.mujoco_physics` utility applies these assets without loading a checkpoint; motor limits are resolved from the URDF and supplied actuator configuration. Other tasks can use their own assets through the same utility, not inherit PUFO parameters implicitly. `sim2sim_rp1_pufo.py` and `sim2sim_rp1_ufo.py` accept `--physics-asset PATH` to select another asset. Regenerate the physics JSON with `scripts/tools/export_mujoco_physics.py --model MODEL.mjb --urdf ROBOT.urdf --output ASSET.json --physics-dt SECONDS` from a nonrandomized, single-robot Newton model with a ground plane.

The terrain assets `rp1_simple_terrain/rp1_simple_terrain.xml` and `rp1_simple_terrain/meta.json` are pre-generated; the old machine-specific terrain exporter has been removed. The metadata supplies reset positions and terrain descriptions, while `robot_24dof_newton_physics.json` supplies Newton collision, contact, and solver parameters. Both JSON files use indented formatting. The physics exporter above regenerates only the physics JSON, not the terrain. Install both terrain files from the robot asset bundle; an external UFO checkout is not required.

With Isaac Lab 3, `effort_limit_sim` is a solver-joint limit alias, not the explicit actuator's internal torque limit. Set `actuator_effort_limit` explicitly when that is intended. This asset reorganization does not change training motor settings.

Read actuator torques through `articulation.actuators.applied_effort`; `ArticulationData.applied_torque` is a deprecated alias of the same buffer in Isaac Lab 3. AMP environments also keep `env.torque_ratio_peak`, the peak of |applied effort| / effort limit over the physics substeps of the current policy step, which `joint_torque_saturation_l2` reads.

## Script Guide

Paths below are relative to `robolab/scripts/`. Standalone diagnostic tools need not be imported by training to remain useful. This inventory documents their roles, not a claim that every legacy GUI entry point has been validated on the current Newton stack.

| Entry | Purpose and Status |
| --- | --- |
| `rsl_rl/train.py`, `rsl_rl/play.py`, `rsl_rl/export_*_deploy.py` | Main training, simulation playback, and CPU policy export. Keep. |
| `smoke_newton_env.py` | Creates, resets, and steps an environment without PPO; checks finite outputs and optional Parkour colliders, PUFO contacts, and compact depth replay. Keep for regressions. |
| `tools/export_mujoco_physics.py` | Regenerates collision/contact/solver JSON from a nominal compiled model. Not required on each run, but needed after physics-asset changes. Keep. |
| `tools/list_envs.py` | Lists registered RoboLab task IDs without launching Kit. |
| `tools/visualize_robot.py`, `tools/visualize_terrain.py`, `tools/visualize_depth_domain_randomization.py` | Inspect robot joint/link order, terrain, and camera noise. Keep as optional diagnostics; these use AppLauncher-based scenes. |
| `bind_gpu_local_rank.py` | Optional torchrun wrapper binding each worker to CPUs local to its GPU. Requires explicit `CUDA_VISIBLE_DEVICES` and Linux NUMA topology. |
| `mujoco/sim2sim_*.py` | MuJoCo deployment checks with task-specific observation/action contracts. The RP1 AMP, UFO, and PUFO entries run offscreen; the RPO entries need a display and have not been re-validated against current policies. |

A GPU environment smoke test:

```bash
export UV_PROJECT_ENVIRONMENT=/data/zym/uv/roboparty/.venv
uv run python robolab/scripts/smoke_newton_env.py \
  --task RP1-AMP --num_envs 2 --steps 4 --device cuda:0
```

## References

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab)
- [Newton](https://github.com/newton-physics/newton)
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
- [MuJoCo](https://github.com/google-deepmind/mujoco)
