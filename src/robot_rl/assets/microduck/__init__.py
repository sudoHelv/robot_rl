"""MicroDuck walking model from Pollen Robotics."""

from pathlib import Path
from typing import TYPE_CHECKING

import mujoco

if TYPE_CHECKING:
    from mjlab.entity import EntityCfg

ROBOT_XML = Path(__file__).with_name("robot_walk.xml")
SCENE_XML = Path(__file__).with_name("scene_walk.xml")


def get_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(ROBOT_XML))


def get_microduck_cfg() -> "EntityCfg":
    """Start in the scene's STAND pose with the native MJCF position servos."""
    # mjlab discovers our task plugin during its own import.
    from mjlab.actuator import XmlActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.12),
            joint_pos={
                ".*hip_yaw": 0.0,
                "left_hip_roll": -0.08726646259971647,
                "right_hip_roll": 0.08726646259971647,
                "left_hip_pitch": -0.457924,
                "right_hip_pitch": 0.457924,
                "left_knee": -0.004940,
                "right_knee": 0.004940,
                "left_ankle": 0.452984,
                "right_ankle": -0.452984,
                "(neck|head)_pitch": 0.3490658503988659,
                "head_(yaw|roll)|mouth": 0.0,
            },
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(XmlActuatorCfg(target_names_expr=(".*hip_.*", ".*knee", ".*ankle", "neck_pitch", "head_(pitch|roll|yaw)", "mouth")),),
        ),
    )
