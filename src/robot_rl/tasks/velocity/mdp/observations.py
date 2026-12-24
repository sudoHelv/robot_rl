"""Reference gait clock for each parallel environment."""

import torch


def gait_phase(env, period: float) -> torch.Tensor:
    """Return [sin, cos] of the episode clock, starting at [0, 1]."""
    if period <= 0:
        raise ValueError("Gait period must be positive")
    steps_per_cycle = period / env.step_dt
    phase = torch.remainder(env.episode_length_buf, steps_per_cycle) / steps_per_cycle
    angle = 2 * torch.pi * phase
    return torch.stack((angle.sin(), angle.cos()), dim=-1)
