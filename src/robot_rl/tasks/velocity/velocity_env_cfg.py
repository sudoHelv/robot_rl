"""Flat-ground velocity tracking with a privileged linear velocity for the critic."""

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import (
    UniformVelocityCommandCfg, track_angular_velocity, track_linear_velocity,
)
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from .mdp.actions import LegPositionActionCfg
from .mdp.observations import gait_phase


def make_velocity_env_cfg(robot, leg_names, base_body, play=False, *, gait_period):
    def observations(privileged):
        legs = SceneEntityCfg("robot", joint_names=leg_names)
        terms = {
            "angular_velocity": ObservationTermCfg(func=mdp.base_ang_vel),
            "gravity": ObservationTermCfg(func=mdp.projected_gravity),
            "command": ObservationTermCfg(
                func=mdp.generated_commands, params={"command_name": "twist"}
            ),
            "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel, params={"asset_cfg": legs}),
            "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": legs}),
            "actions": ObservationTermCfg(func=mdp.last_action),
        }
        if gait_period is not None:
            terms["gait_phase"] = ObservationTermCfg(
                func=gait_phase, params={"period": gait_period}
            )
        if privileged:
            terms["linear_velocity"] = ObservationTermCfg(func=mdp.base_lin_vel)
        return ObservationGroupCfg(terms=terms, concatenate_terms=True)

    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            entities={"robot": robot}, terrain=TerrainEntityCfg(terrain_type="plane"),
            num_envs=1 if play else 16, extent=1.0,
        ),
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot", body_name=base_body, distance=0.75,
        ),
        sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.002)),
        decimation=10,
        episode_length_s=20.0,
        observations={"actor": observations(False), "critic": observations(True)},
        actions={"joint_pos": LegPositionActionCfg(
            entity_name="robot", actuator_names=leg_names, scale=0.25,
        )},
        commands={"twist": UniformVelocityCommandCfg(
            entity_name="robot", resampling_time_range=(3.0, 8.0),
            rel_standing_envs=0.1,
            debug_vis=True,
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.2, 0.4), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-0.5, 0.5),
            ),
        )},
        rewards={
            "linear": RewardTermCfg(func=track_linear_velocity, weight=2.0,
                                    params={"command_name": "twist", "std": 0.2}),
            "yaw": RewardTermCfg(func=track_angular_velocity, weight=1.0,
                                 params={"command_name": "twist", "std": 0.4}),
            "upright": RewardTermCfg(func=mdp.flat_orientation_l2, weight=-2.0),
            "smooth": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
            "limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
            "fall": RewardTermCfg(func=mdp.is_terminated, weight=-10.0),
        },
        terminations={
            "timeout": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "tilt": TerminationTermCfg(func=mdp.bad_orientation, params={"limit_angle": 1.0}),
            "low": TerminationTermCfg(func=mdp.root_height_below_minimum,
                                      params={"minimum_height": 0.065}),
        },
    )
