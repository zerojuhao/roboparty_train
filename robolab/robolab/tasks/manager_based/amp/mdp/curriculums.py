"""Command curricula driven by episode tracking scores."""

import warnings

import torch
import torch.distributed as dist

from isaaclab.managers import ManagerTermBase


class VelocityTrackingCurriculum(ManagerTermBase):
    """Per-environment forward speed caps raised or lowered from episode tracking scores.

    Same as the official RP1-AMP-Run curriculum. Needs ``FilteredUniformVelocityCommand`` with
    ``per_env_speed_caps=True``; caps are synchronized and checkpointed across ranks.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        p = cfg.params
        self.command = env.command_manager.get_term(p['command_name'])
        if not all(hasattr(self.command, k) for k in ('speed_caps', 'tracking_xy', 'tracking_yaw')):
            raise ValueError('VelocityTrackingCurriculum needs FilteredUniformVelocityCommand with per_env_speed_caps=True.')
        self.minimum, self.maximum = p['min_velocity'], p['max_velocity']
        initial = self.command.cfg.ranges.lin_vel_x[1]
        if not self.minimum <= initial <= self.maximum or p['step_size'] <= 0:
            raise ValueError('Invalid initial forward speed cap, bounds or step.')
        self._stats = {'max_velocity': initial, 'mean_velocity': initial}
        self._global_caps = None

    def __call__(self, env, env_ids, command_name, min_velocity, max_velocity, step_size,
                 lin_vel_threshold, ang_vel_threshold):
        cmd = self.command
        # Zero-length resets initialize the simulation; they are not scored episodes.
        valid = env.episode_length_buf[env_ids] > 0
        xy, yaw = cmd.tracking_xy[env_ids], cmd.tracking_yaw[env_ids]
        up = valid & (xy > lin_vel_threshold[1]) & (yaw > ang_vel_threshold[1])
        down = valid & (xy < lin_vel_threshold[0]) & ~up
        delta = up.float() - down.float()
        cmd.speed_caps[env_ids] = (cmd.speed_caps[env_ids] + step_size * delta).clamp(min_velocity, max_velocity)
        return self.state()

    def state(self):
        return self._stats.copy()

    def synchronize(self):
        # Every rank reaches this hook; only the writer reaches checkpoint_state().
        caps = self.command.speed_caps.detach().contiguous()
        if dist.is_available() and dist.is_initialized():
            size = dist.get_world_size() * caps.numel()
            if self._global_caps is None or self._global_caps.numel() != size:
                self._global_caps = caps.new_empty(size)
            dist.all_gather_into_tensor(self._global_caps, caps)
        else:
            self._global_caps = caps.clone()
        high, mean = torch.stack((self._global_caps.max(), self._global_caps.mean())).tolist()
        self._stats = {'max_velocity': high, 'mean_velocity': mean}
        return self.state()

    def checkpoint_state(self):
        caps = self._global_caps
        if caps is None:
            if dist.is_available() and dist.is_initialized():
                raise RuntimeError('Synchronize all ranks before saving speed caps.')
            caps = self.command.speed_caps
        return {'schema_version': 1, 'max_velocity': caps.max().item(), 'speed_caps': caps.detach().cpu().clone()}

    def restore_checkpoint_state(self, state):
        dst = self.command.speed_caps
        distributed = dist.is_available() and dist.is_initialized()
        world, rank = (dist.get_world_size(), dist.get_rank()) if distributed else (1, 0)
        if 'speed_caps' in state:
            values = torch.as_tensor(state['speed_caps'], device=dst.device, dtype=dst.dtype).flatten()
            if values.numel() == 0 or not torch.isfinite(values).all():
                raise ValueError('Invalid saved speed caps.')
            total = dst.numel() * world
            if total != values.numel():
                warnings.warn('Environment count changed: resampling the saved speed-cap distribution.')
                ids = torch.arange(total, device=dst.device) * values.numel() // total
                values = values[ids]
            self._global_caps = values.clamp(self.minimum, self.maximum).contiguous()
            dst.copy_(self._global_caps.narrow(0, rank * dst.numel(), dst.numel()))
            self._stats = {'max_velocity': self._global_caps.max().item(),
                           'mean_velocity': self._global_caps.mean().item()}
        else:
            cap = min(self.maximum, max(self.minimum, float(state['max_velocity'])))
            dst.fill_(cap)
            self._stats = {'max_velocity': cap, 'mean_velocity': cap}
            self._global_caps = dst.new_full((world * dst.numel(),), cap)
        self.command.tracking_xy.zero_()
        self.command.tracking_yaw.zero_()
