"""Evaluation-only failure curriculum; no training termination or reward changes."""

import torch

from .motion_phase_curriculum import MotionPhaseCurriculum


def bin_features(arrays, starts, frame_counts, fps):
    """PartyMimic's five motion statistics in clip-local one-second bins."""
    counts = torch.ceil((frame_counts.cpu() - 1) / fps).long()
    features = torch.zeros(len(starts), int(counts.max()), 5)
    for row, (start, frames) in enumerate(zip(starts.cpu().tolist(), frame_counts.cpu().tolist())):
        for b in range(int(counts[row])):
            lo, hi = start + round(b * fps), start + min(round((b + 1) * fps), frames)
            z = arrays['body_pos_w'][lo:hi, 0, 2]
            speed = arrays['body_lin_vel_w'][lo:hi, 0, :2].norm(dim=-1)
            yaw = arrays['body_ang_vel_w'][lo:hi, 0, 2].abs()
            joint_speed = arrays['joint_vel'][lo:hi].norm(dim=-1)
            features[row, b] = torch.stack((z.mean(), z.std(correction=0),
                                           speed.mean().log1p(), yaw.mean(), joint_speed.mean().log1p()))
    return features


def cluster_bins(features, k):
    x = features.cpu()
    x = (x - x.mean(0)) / x.std(0, correction=0).clamp_min(1e-6)
    generator = torch.Generator().manual_seed(0)
    centers = x[torch.randperm(len(x), generator=generator)[:k]].clone()
    for _ in range(50):
        labels = torch.cdist(x, centers).argmin(1)
        for j in range(len(centers)):
            selected = labels == j
            if selected.any():
                centers[j] = x[selected].mean(0)
    return torch.cdist(x, centers).argmin(1)


class EvalMotionCurriculum(MotionPhaseCurriculum):
    """Joint clip/start distribution with coverage, progress and pre-failure resets.

    Failure thresholds are measured by the evaluator. Difficulty uses UFO's
    continuous error, not PartyMimic's return. Progress is an evaluation-round
    EMA, not a replica of PartyMimic's online Cover allocator.
    """

    def __init__(self, lengths, features, base_weights, *, clusters=24,
                 failure_mix=0.3, progress_mix=0.2):
        super().__init__(lengths)
        self.failure_mix, self.progress_mix = failure_mix, progress_mix
        self.labels = torch.full_like(self.valid, -1, dtype=torch.long)
        self.labels[self.valid] = cluster_bins(features[self.valid.cpu()], clusters).to(self.lengths.device)
        mass = base_weights[:, None].expand_as(self.errors)[self.valid]
        labels = self.labels[self.valid]
        totals = torch.zeros(int(labels.max()) + 1, device=mass.device).scatter_add_(0, labels, mass)
        self.floor = torch.zeros_like(self.errors)
        self.floor[self.valid] = mass / totals[labels]
        self.floor /= self.floor.sum()
        self.failures = torch.zeros_like(self.errors)
        self.progress = torch.zeros_like(self.errors)
        self.history = self.floor.clone()
        self.refresh()

    def update(self, motion_id, errors, first_failure_frame, dt):
        values = torch.as_tensor(errors, device=self.lengths.device, dtype=torch.float32)
        if first_failure_frame >= 0:
            values = values[:first_failure_frame + 1]
        bins = (torch.arange(len(values), device=values.device) * dt).long()
        bins = bins.clamp_max(int(self.valid[motion_id].sum()) - 1)
        for b in bins.unique().tolist():
            value = values[bins == b].mean()
            if self.seen[motion_id, b]:
                gain = (self.errors[motion_id, b] - value).clamp_min(0)
                self.progress[motion_id, b].lerp_(gain, 0.2)
                self.errors[motion_id, b].lerp_(value, 1 - self.ema)
            else:
                self.errors[motion_id, b] = value
            self.seen[motion_id, b] = True
        self.failures[motion_id] *= 0.9
        if first_failure_frame >= 0:
            b = max(0, int(first_failure_frame * dt) - 1)
            self.failures[motion_id, b] += 0.1
        self.updates[motion_id] += 1

    def refresh(self):
        logits = (self.temperature * self.errors.clamp(max=10)).masked_fill(~self.valid, -torch.inf)
        difficulty = self.floor * torch.exp(logits - logits.max())
        difficulty /= difficulty.sum()
        progress = self.floor * (0.05 + self.progress)
        progress /= progress.sum()
        adaptive = (1 - self.progress_mix) * difficulty + self.progress_mix * progress
        joint = 0.5 * self.floor + 0.4 * adaptive + 0.1 * self.history
        self.history.lerp_(adaptive, 0.1)
        failure_mass = self.failures.sum()
        if failure_mass > 0:
            joint = (1 - self.failure_mix) * joint + self.failure_mix * self.failures / failure_mass
        self.joint = joint / joint.sum()

    def probabilities(self):
        return self.joint / self.joint.sum(-1, keepdim=True)

    def motion_probabilities(self):
        return self.joint.sum(-1)

    def state_dict(self):
        return {name: getattr(self, name).clone() for name in
                ('errors', 'seen', 'history', 'updates', 'failures', 'progress', 'labels', 'floor', 'joint')}

    def load_state_dict(self, state):
        for name, value in state.items():
            getattr(self, name).copy_(value)
