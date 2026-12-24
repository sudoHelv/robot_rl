from robot_rl.assets.microduck import get_microduck_cfg, get_spec
from ...velocity_env_cfg import make_velocity_env_cfg


def standing_spec():
    # Match scripts/check_model.py without changing the original servo model.
    spec = get_spec()
    for actuator in spec.actuators:
        actuator.gainprm[0] = 6.0
        actuator.biasprm[1:3] = (-6.0, -0.08)
    return spec


def microduck_flat_env_cfg(play=False, *, gait_period=0.6):
    robot = get_microduck_cfg()
    robot.spec_fn = standing_spec
    return make_velocity_env_cfg(
        robot, ("(left|right)_.*",), "trunk_base", play, gait_period=gait_period
    )
