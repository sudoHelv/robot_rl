from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import microduck_flat_env_cfg
from .rl_cfg import microduck_ppo_runner_cfg

register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck",
    env_cfg=microduck_flat_env_cfg(),
    play_env_cfg=microduck_flat_env_cfg(play=True),
    rl_cfg=microduck_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

# Keep existing 39-input checkpoints usable without mixing training runs.
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck-Legacy",
    env_cfg=microduck_flat_env_cfg(gait_period=None),
    play_env_cfg=microduck_flat_env_cfg(play=True, gait_period=None),
    rl_cfg=microduck_ppo_runner_cfg(experiment_name="microduck_velocity"),
    runner_cls=VelocityOnPolicyRunner,
)
